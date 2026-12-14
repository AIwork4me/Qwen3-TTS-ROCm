"""Offline, single-GPU smoke comparison for the Studio's pinned snapshots.

Use the pinned runtime/ on PYTHONPATH. Each invocation owns a fresh process.
The optional graph trial is research only. It never changes the selector.
"""

import argparse
import functools
import hashlib
import json
import os
import platform
import time
from importlib.metadata import version
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import qtt_runtime as qtt
import soundfile as sf
import torch

REVS = {
    "VoiceDesign": "5ecdb67327fd37bb2e042aab12ff7391903235d3",
    "Base": "fd4b254389122332181a7c3db7f27e918eec64e3",
}
TEXT = "为什么 GPU 适合并行计算？"
NEXT = "我们先看一个简单的例子。"
STYLE = "自然清晰的普通话，温暖沉稳的成年女声，像在给朋友讲解科学原理。"


def digest(values):
    return hashlib.sha256(values.tobytes()).hexdigest()


def measure(tts, call, seed, reference_frames):
    tokenizer = tts.model.speech_tokenizer
    original = tokenizer.decode
    box = {}

    @functools.wraps(original)
    def traced(*args, **kwargs):
        batch = args[0] if args else kwargs["x"]
        box["codes"] = batch[0]["audio_codes"].detach().clone()
        return original(*args, **kwargs)

    tokenizer.decode = traced
    try:
        torch.manual_seed(seed)
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        start = time.perf_counter()
        wavs, rate = call()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
    finally:
        tokenizer.decode = original
    samples = np.asarray(wavs[0], dtype="<f4")
    # Base concatenates the reference before decode, then removes it from PCM.
    codes = box["codes"][reference_frames:].cpu().numpy()
    if (
        rate != 24000
        or samples.ndim != 1
        or not samples.size
        or not np.isfinite(samples).all()
        or np.mean(samples**2) <= 0.0005**2
        or np.mean(np.abs(samples) >= 0.9999) >= 0.01
        or not 0 < len(codes) < 255
    ):
        raise RuntimeError("Audio sanity check or generation budget failed")
    seconds = len(samples) / rate
    row = {
        "seed": seed,
        "codec_sha256": digest(codes),
        "frames": len(codes),
        "pcm_f32_sha256": digest(samples),
        "samples": len(samples),
        "rate": rate,
        "audio_s": seconds,
        "generation_s": elapsed,
        "rtf": elapsed / seconds,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
    }
    return row, samples


def run(args, report, save):
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError("No ROCm GPU")
    report.update(
        os=platform.platform(),
        python=platform.python_version(),
        rocm=version("rocm"),
        runtime=qtt.__version__,
        verification=qtt.verification(),
        memory_bytes=torch.cuda.get_device_properties(0).total_memory,
    )
    save()
    x = torch.ones((1, 2, 64, 64), device="cuda:0", dtype=torch.bfloat16)
    report["bf16"] = bool((x @ x).eq(64).all())
    report["sdpa"] = bool(torch.nn.functional.scaled_dot_product_attention(x, x, x).eq(1).all())
    mask = torch.ones((1, 143), device="cuda:0", dtype=torch.long)
    report["long_positions"] = mask.float().cumsum(-1).tolist()[0] == list(range(1, 144))
    report["bool_positions"] = mask.ne(0).float().cumsum(-1).tolist()[0] == list(range(1, 144))
    save()
    if not all(report[k] for k in ("bf16", "sdpa", "long_positions", "bool_positions")):
        raise RuntimeError("Failed basic GPU checks")
    if report["verification"]["verified_platform"]:
        raise RuntimeError("This smoke probe targets unqualified devices only")
    if args.device_only:
        with qtt.graph_backend(None, backend="auto") as sel:
            report.update(auto=sel.backend, reason=sel.reason)
        return
    from qwen_tts import Qwen3TTSModel

    kind = args.kind
    rev = REVS[kind]
    report.update(kind=kind, revision=rev, trials=[], binary_rope=False)
    save()
    tts = Qwen3TTSModel.from_pretrained(
        str(args.models / rev), device_map="cuda:0", dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if not all(p.is_cuda for p in tts.model.parameters()):
        raise RuntimeError("Model not fully on GPU")
    params = {"language": "Auto", "non_streaming_mode": True, "max_new_tokens": 256}
    reference_frames = 0
    if kind == "Base":
        ref = args.out.parent / "probe-reference.wav"
        report["reference_wav_sha256"] = hashlib.sha256(ref.read_bytes()).hexdigest()
        prompt = tts.create_voice_clone_prompt(ref_audio=str(ref), ref_text=TEXT, x_vector_only_mode=False)
        reference_frames = len(prompt[0].ref_code)
        report["reference_frames"] = reference_frames
        call = functools.partial(tts.generate_voice_clone, text=NEXT, voice_clone_prompt=prompt, **params)
    else:
        call = functools.partial(tts.generate_voice_design, text=TEXT, instruct=STYLE, **params)

    with qtt.graph_backend(tts, backend="auto") as sel:
        report.update(auto=sel.backend, reason=sel.reason)
        save()
        if sel.backend != "official":
            raise RuntimeError("This comparison requires auto -> official on an unqualified device")
        ref_row, samples = measure(tts, call, args.seed, reference_frames)
        report["trials"].append(dict(backend=sel.backend, **ref_row))
        if kind == "VoiceDesign":
            sf.write(args.out.parent / "probe-reference.wav", samples, ref_row["rate"], subtype="FLOAT")
        save()
        if args.repeat_official:
            row, _ = measure(tts, call, args.seed, reference_frames)
            row.update(
                backend="official_repeat",
                same_codes=row["codec_sha256"] == ref_row["codec_sha256"],
                same_pcm=row["pcm_f32_sha256"] == ref_row["pcm_f32_sha256"],
            )
            report["trials"].append(row)
            save()
            if not row["same_codes"] or not row["same_pcm"]:
                raise RuntimeError("Official repeat was not bit-exact")
    if args.graph_trial:
        with qtt.graph_backend(tts, backend="rocm_graph", research=True) as sel:
            for i in range(2):
                n = sel.stats["replays"]
                row, _ = measure(tts, call, args.seed, reference_frames)
                row.update(
                    backend="research_f4",
                    run=i + 1,
                    replays=sel.stats["replays"] - n,
                    fallbacks=list(sel.stats["fallbacks"]),
                    capture_ms=dict(sel.stats["capture_ms"]),
                    same_codes=row["codec_sha256"] == ref_row["codec_sha256"],
                    same_pcm=row["pcm_f32_sha256"] == ref_row["pcm_f32_sha256"],
                )
                report["trials"].append(row)
                save()
                if not row["replays"] or row["fallbacks"] or not row["same_codes"] or not row["same_pcm"]:
                    raise RuntimeError("Graph trial failed parity or replay check")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=os.getenv("VDS_MODELS"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--kind", choices=REVS, default="VoiceDesign")
    parser.add_argument("--seed", type=int, default=101)
    parser.add_argument("--device-only", action="store_true")
    parser.add_argument("--graph-trial", action="store_true")
    parser.add_argument("--repeat-official", action="store_true")
    args = parser.parse_args()
    if not args.device_only and not args.models:
        parser.error("Supply --models or VDS_MODELS")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "running"}

    def save():
        text = json.dumps(report, indent=2, ensure_ascii=False)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(text, flush=True)

    try:
        run(args, report, save)
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__)
        raise
    else:
        report.update(status="passed")
    finally:
        save()


if __name__ == "__main__":
    main()
