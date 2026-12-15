"""Sequential controller and short-lived, single-device worker. See plan.json."""

import contextlib
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import time
import traceback
from copy import deepcopy
from importlib.metadata import version
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
PLAN = json.loads((HERE / "plan.json").read_bytes())
ASSETS = HERE.parents[1] / "QTT-GRAPH-1.0/configs/f01_assets.json"
F01 = json.loads(ASSETS.read_bytes())
BOTH = ["B1", "F4"]
INITIAL_VD = "1eb6abbe50760fc9bfb2827f7547fb8bf582fe2f8046bdefc96be42baaec7042"


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def spoken(key):
    """bench_b0.spoken_text, without importing the desktop loader."""
    if key == "new_text_a_intro":
        return spoken("new_text_a").split("？")[0] + "？"
    rules = F01["pronunciation_dictionary_v1_8_0"]
    replacements = rules["replacements"]
    boundary = r"(?<![A-Za-z0-9_.+-]){}(?![A-Za-z0-9_.+-])"
    tokens = "|".join(map(re.escape, sorted(replacements, key=len, reverse=True)))
    text = F01["texts"][key]["display_text"]
    text = re.sub(boundary.format("(?:" + tokens + ")"), lambda m: replacements[m[0]], text)
    for k, v in rules["verified_prosody_rules"].items():
        text = re.sub(boundary.format(re.escape(k)), v, text)
    return text


def cases(model):
    return [k for k, v in PLAN["cases"].items() if v[0] == model]


def matrix():
    for model in PLAN["models"]:
        for i, scenario in enumerate(cases(model)):
            for j, seed in enumerate(PLAN["cases"][scenario][2]):
                for arm in BOTH[:: (-1) ** (3 * i + j)]:
                    yield f"{scenario}-{seed}-{arm}", model
        for tag in PLAN["tags"]:
            yield f"{model}-{tag}", model


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def run(out):
    out.mkdir(exist_ok=True, parents=True)
    for key, _ in matrix():
        dest = out / (key + ".json")
        if dest.exists():
            prev = json.loads(dest.read_bytes())
            allowed = [fingerprints()]
            if key.startswith("vd_"):
                allowed.append({**allowed[0], "campaign.py": INITIAL_VD})
            if prev["done"] and prev["source"] in allowed and prev["key"] == key:
                continue
            raise RuntimeError(f"Archive incomplete or changed run before retrying {key}")
        print(time.strftime("%H:%M:%S"), key, flush=True)
        with (out / (key + ".log")).open("xb") as log:
            cmd = [sys.executable, __file__, str(out), key]
            job = subprocess.run(
                [*cmd, str(time.perf_counter_ns())], stdout=log, stderr=subprocess.STDOUT, check=False
            )
        # Windows qtt.hard_exit deliberately exits nonzero. Require the final atomic marker.
        if not dest.exists() or not json.loads(dest.read_bytes())["done"]:
            raise RuntimeError(f"Check {key}.log, worker exit {job.returncode}")


def fingerprints():
    return {p.name: digest(p.read_bytes()) for p in [Path(__file__), HERE / "plan.json", ASSETS]}


def worker(out, key, launched):
    import numpy as np
    import qtt_runtime as qtt
    import soundfile as sf
    import torch
    from qtt_runtime import fused_860m
    from qwen_tts import Qwen3TTSModel

    def now():
        torch.cuda.synchronize()
        return time.perf_counter()

    def sha(arr):
        return digest(arr.tobytes())

    def cpu(tensor):
        return tensor.detach().cpu().contiguous().numpy()

    model = dict(matrix())[key]
    rev = PLAN["models"][model]
    formal = key.split("-")[-1] in PLAN["tags"]
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_cudnn_sdp(False)
    attention = qtt.ensure_runnable_attention(probe=False)
    gpu = torch.cuda.get_device_properties(0)
    if "gfx1152" not in gpu.gcnArchName:
        raise RuntimeError(gpu.name)
    load_start = now()
    tts = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / rev),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    loaded = now()
    prompt = None
    ref_frames = 0
    ref = out / "engineering_only.wav"
    if model == "Base":
        prompt = tts.create_voice_clone_prompt(
            ref_audio=str(ref), ref_text=spoken("casting_short_vd"), x_vector_only_mode=False
        )
        ref_frames = len(prompt[0].ref_code)
    encoded = now()
    with contextlib.ExitStack() as stack:

        def start_graph():
            sel = stack.enter_context(fused_860m.backend(tts, rev))
            if sel.backend != "full_graph" or sel.stats.get("profile") != "860m-f4-v2":
                raise RuntimeError(sel.reason)
            return sel.runtime, sel.stats

        rt, stats = start_graph() if key.endswith("-F4") else (None, {})
        ready = now()
        rows = []
        data = {
            "key": key,
            "model": model,
            "revision": rev,
            "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(time.time() - (ready - launched))),
            "python": sys.version.split()[0],
            "torch": str(torch.__version__),
            "gpu": gpu.name,
            "arch": gpu.gcnArchName,
            "attention": attention,
            "sampling": tts.generate_defaults,
            "profile": stats.get("profile"),
            "init_s": load_start - launched,
            "load_s": loaded - load_start,
            "icl_s": encoded - loaded,
            "setup_s": ready - encoded,
            "reference_frames": ref_frames,
            "records": rows,
            "done": False,
        }
        if prompt is not None:
            data.update(
                reference_sha=digest(ref.read_bytes()),
                ref_codes_sha=sha(cpu(prompt[0].ref_code)),
                speaker_sha=sha(cpu(prompt[0].ref_spk_embedding.view(torch.uint8))),
            )

        def measure(phase, scenario, seed, arm, cap=PLAN["max_new_tokens"]):
            if rt is not None:
                if arm == "F4":
                    rt.install()
                else:
                    rt.remove()
                    rt.decode_ready = False
            before = deepcopy(stats)
            box = {}
            talker = tts.model.talker
            tokenizer = tts.model.speech_tokenizer
            original = talker.generate
            decode = tokenizer.decode
            text = spoken(PLAN["cases"][scenario][1])
            kw = {"text": text, "language": PLAN["language"], "max_new_tokens": cap}

            @functools.wraps(original)
            def trace(*a, **k):
                result = original(*a, **k)
                box["tokens"] = result.sequences
                box["cap"] = k["max_new_tokens"]
                return result

            @functools.wraps(decode)
            def observe(*a, **k):
                box["decode"] = time.perf_counter()
                result = decode(*a, **k)
                box["codes"] = (a[0] if a else k["x"])[0]["audio_codes"].detach().clone()
                return result

            with patch.object(talker, "generate", trace), patch.object(tokenizer, "decode", observe):
                torch.manual_seed(seed)
                torch.cuda.reset_peak_memory_stats()
                start = now()
                if prompt is None:
                    wavs, sr = tts.generate_voice_design(instruct=F01["voice_description_v4_0"], **kw)
                else:
                    wavs, sr = tts.generate_voice_clone(voice_clone_prompt=prompt, **kw)
                end = now()
            peak = torch.cuda.max_memory_allocated()
            gpu_rng = sha(cpu(torch.cuda.get_rng_state()))
            cpu_rng = sha(cpu(torch.get_rng_state()))
            pcm = np.ascontiguousarray(wavs[0])
            codes = cpu(box["codes"])
            tokens = cpu(box["tokens"])
            frames = len(codes) - ref_frames
            eos = int(tts.model.config.talker_config.codec_eos_token_id)
            wall = end - start
            audio = len(pcm) / int(sr)
            if box["cap"] != cap:
                raise ValueError("token cap changed")
            seen = before.get("capture_ms", {})
            row = {
                "phase": phase,
                "scenario": scenario,
                "arm": arm,
                "seed": seed,
                "text_chars": len(text),
                "text_sha": digest(text.encode()),
                "cap": cap,
                "wall_s": wall,
                "decode_tail_s": end - box["decode"],
                "audio_s": audio,
                "rtf": wall / audio if audio else None,
                "peak_bytes": peak,
                "frames": frames,
                "codes_shape": list(codes.shape),
                "codes_dtype": str(codes.dtype),
                "codes_sha": sha(codes),
                "new_sha": sha(codes[ref_frames:]),
                "pcm_shape": list(pcm.shape),
                "pcm_dtype": str(pcm.dtype),
                "sr": int(sr),
                "pcm_sha": sha(pcm),
                "tokens_sha": sha(tokens),
                "tokens_shape": list(tokens.shape),
                "tokens_dtype": str(tokens.dtype),
                "last": int(tokens[0, -1]),
                "eos": eos,
                "complete": bool(
                    0 < frames < cap - 1
                    and tokens[0, -1] == eos
                    and tokens.shape[-1] == frames + 1
                    and not np.any(codes[ref_frames:, 0] == eos)
                    and audio > 0
                    and np.isfinite(pcm).all()
                ),
                "gpu_rng": gpu_rng,
                "cpu_rng": cpu_rng,
                "captures_ms": {k: v for k, v in stats.get("capture_ms", {}).items() if k not in seen},
                "fallbacks": stats.get("fallbacks", [])[len(before.get("fallbacks", [])) :],
                **{
                    k: stats.get(k, 0) - before.get(k, 0)
                    for k in ["replays", "grows", "frame_checks", "immediate_convs"]
                },
            }
            if not rows:
                row.update(launch_to_audio_s=end - launched, pre_api_s=start - ready)
            if phase == "cold" and key == "vd_short-101-B1":
                if not row["complete"]:
                    raise RuntimeError("incomplete ICL reference")
                sf.write(ref, pcm, sr, subtype="PCM_16")
                data["reference_sha"] = digest(ref.read_bytes())
            rows.append(row)
            write_json(out / (key + ".json"), data)
            print(
                phase,
                scenario,
                seed,
                arm,
                round(wall, 2),
                frames,
                row["complete"],
                row["captures_ms"],
                row["fallbacks"],
                flush=True,
            )
            return row

        if formal:
            short = cases(model)[0]
            # Do not overlap asynchronous MIOpen initialization with the first B1 warmup.
            seed, cap = PLAN["warmup"]
            measure("warmup", short, seed, "B1", cap)
            begin = now()
            rt, stats = start_graph()
            data.update(deferred_setup_s=now() - begin, profile=stats["profile"])
            measure("warmup", short, seed, "F4", cap)
            captures = []
            for rep in range(3):
                for scenario in cases(model)[:2]:
                    seed = PLAN["cases"][scenario][2][rep]
                    for arm in BOTH:
                        record = measure("formal", scenario, seed, arm)
                        if arm == "F4" and record["captures_ms"]:
                            captures.append((scenario, seed))
            for scenario, seed in captures:
                for arm in reversed(BOTH):
                    measure("reverse", scenario, seed, arm)
        else:
            scenario, number, arm = key.split("-")
            for phase in ["cold", "repeat"]:
                measure(phase, scenario, int(number), arm)
        data.update(
            source=fingerprints(),
            runtime={p.name: digest(p.read_bytes()) for p in sorted(Path(qtt.__file__).parent.glob("*.py"))},
            packages={k: version(k) for k in ["qwen-tts", "transformers", "numpy", "soundfile"]},
            decoder_setup_s=stats.get("decoder_setup"),
        )
    data["done"] = True
    write_json(out / (key + ".json"), data)
    qtt.hard_exit()


if __name__ == "__main__":
    folder = Path(sys.argv[1]).resolve()
    if len(sys.argv) == 2:
        run(folder)
    else:
        try:
            worker(folder, sys.argv[2], int(sys.argv[3]) / 1e9)
        except BaseException:
            traceback.print_exc()
            sys.stderr.flush()
            if "qtt_runtime" in sys.modules and hasattr(sys.modules["qtt_runtime"], "hard_exit"):
                sys.modules["qtt_runtime"].hard_exit(1)
            raise
