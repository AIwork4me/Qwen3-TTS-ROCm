"""Same-process matched samples on gfx1152. Run each case in a fresh process."""

import argparse
import functools
import json
import os
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import probe_studio as probe
import qtt_runtime as qtt
import torch
from qtt_runtime.gfx1152 import predictor_backend
from qwen_tts import Qwen3TTSModel


def ablate(tts, call, out):
    """Stop at the decoder input. Compare the common prefix even if lengths differ."""

    class Done(Exception):
        pass

    tokenizer = tts.model.speech_tokenizer
    original = tokenizer.decode
    rows = []
    for seed, paths in (
        (101, ["official", "pred_graph", "full_graph", "static_eager"]),
        (991, ["official", "pred_graph"]),
    ):
        for path in paths:
            captured = []

            def observe(*args, captured=captured, **kwargs):
                batch = args[0] if args else kwargs["x"]
                captured.append(batch[0]["audio_codes"].detach().clone())
                raise Done()

            with nullcontext() if path == "official" else qtt.GraphRuntime(tts, path):
                tokenizer.decode = observe
                torch.manual_seed(seed)
                try:
                    call()
                except Done:
                    pass
                finally:
                    tokenizer.decode = original
                codes = captured[0].cpu().numpy()
                rng = probe.digest(torch.cuda.get_rng_state().numpy())
                if path == "official":
                    ref, ref_rng = codes, rng
                n = min(len(ref), len(codes))
                different = np.argwhere(ref[:n] != codes[:n])
                rows.append(
                    {
                        "path": path,
                        "seed": seed,
                        "frames": len(codes),
                        "codes": probe.digest(codes),
                        "rng": rng,
                        "same_rng": rng == ref_rng,
                        "same_codes": np.array_equal(codes, ref),
                        "first_diff": different[0].tolist() if different.size else None,
                    }
                )
                out.write_text(json.dumps(rows, indent=2) + "\n", "utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["design", "base", "f01", "ablation"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--raw", action="store_true", help="research control without the per-request check")
    args = parser.parse_args()
    args.out.parent.mkdir(exist_ok=True, parents=True)
    if args.case == "base" and not args.reference:
        parser.error("Base requires --reference pointing to the synthetic probe-reference.wav")
    if qtt.platform_info()["gfx"] != "gfx1152":
        raise RuntimeError("Expected gfx1152")
    qtt.ensure_runnable_attention()
    kind = "Base" if args.case == "base" else "VoiceDesign"
    revision = probe.REVS[kind]
    tts = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / revision),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    params = {"language": "Auto", "non_streaming_mode": True, "max_new_tokens": 256}
    reference_frames = 0
    schedule = [(False, [101, 101, 991]), (True, [101, 991, 101]), (False, [101])]
    if kind == "Base":
        prompt = tts.create_voice_clone_prompt(
            ref_audio=str(args.reference), ref_text=probe.TEXT, x_vector_only_mode=False
        )
        reference_frames = len(prompt[0].ref_code)
        call = functools.partial(
            tts.generate_voice_clone, text=probe.NEXT, voice_clone_prompt=prompt, **params
        )
    else:
        text, style = probe.TEXT, probe.STYLE
        if args.case == "f01":
            from studio.domain import blank
            from studio.engine import DICT, EXAMPLE, spec

            text = spec(EXAMPLE["text"], DICT)["spoken_text"]
            style = EXAMPLE["description"]
            params = blank()["params"]
            schedule = [(True, [3185854025]), (False, [3185854025]), (True, [3185854025])]
        call = functools.partial(tts.generate_voice_design, text=text, instruct=style, **params)

    if args.case == "ablation":
        return ablate(tts, call, args.out)

    rows = []
    for fast, seeds in schedule:
        if fast and args.raw:
            backend = qtt.GraphRuntime(tts, "pred_graph")
        elif fast:
            backend = predictor_backend(tts, revision)
        else:
            backend = qtt.graph_backend(tts, backend="official")
        with backend as sel:
            for seed in seeds:
                if fast and not args.raw and sel.backend != "pred_graph":
                    raise RuntimeError(sel.reason)
                n = sel.stats.get("replays", 0)
                checks = sel.stats.get("frame_checks", 0)
                row, _ = probe.measure(tts, call, seed, reference_frames)
                row.update(
                    backend="pred_graph" if fast else "official",
                    rng=probe.digest(torch.cuda.get_rng_state().numpy()),
                    replays=sel.stats.get("replays", 0) - n,
                    checks=sel.stats.get("frame_checks", 0) - checks,
                    fallbacks=list(sel.stats.get("fallbacks", [])),
                )
                reference = next((r for r in rows if r["seed"] == seed), row)
                match = all(row[k] == reference[k] for k in ("codec_sha256", "pcm_f32_sha256", "rng", "rate"))
                rows.append(row)
                report = {"case": args.case, "revision": revision, "raw": args.raw, "rows": rows}
                args.out.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
                print(json.dumps(row), flush=True)
                if not match or (
                    fast
                    and (
                        row["fallbacks"]
                        or row["replays"] != row["frames"]
                        or (not args.raw and row["checks"] != 1)
                    )
                ):
                    raise RuntimeError("Mismatch, unexpected fallback or missing replay/check")


if __name__ == "__main__":
    main()
