"""Isolated parity and latency checks against the stored Studio controls."""

import argparse
import functools
import json
import os
from pathlib import Path

import probe_studio as probe
import qtt_runtime as qtt
import torch
from qtt_runtime.checked_860m import CheckedF4
from qtt_runtime.gfx1152 import predictor_backend
from qtt_runtime.gfx1152_f4 import Aligned
from qwen_tts import Qwen3TTSModel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["design", "base", "f01"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--vector", action="store_true", help="capture the gfx1152 GEMV kernel")
    mode.add_argument("--checked", action="store_true", help="grouped F4 with GEMV and runtime checks")
    parser.add_argument("--compare", action="store_true", help="interleave warmed F2 and official calls")
    a = parser.parse_args()
    if a.case == "base" and not a.reference:
        parser.error("Base requires the synthetic probe-reference.wav")
    controls = json.loads(
        (Path(__file__).resolve().parents[1] / "evidence/gfx1152-f2" / (a.case + ".json")).read_text("utf8")
    )
    ref = {r["seed"]: r for r in controls["rows"] if r["backend"] == "official"}
    rev = controls["revision"]
    qtt.ensure_runnable_attention()
    tts = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / rev),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    rf = 0
    args = {"language": "Auto", "non_streaming_mode": True, "max_new_tokens": 256}
    if a.case == "base":
        prompt = tts.create_voice_clone_prompt(
            ref_audio=str(a.reference), ref_text=probe.TEXT, x_vector_only_mode=False
        )
        rf = len(prompt[0].ref_code)
        call = functools.partial(tts.generate_voice_clone, text=probe.NEXT, voice_clone_prompt=prompt, **args)
    else:
        text, style = probe.TEXT, probe.STYLE
        if a.case == "f01":
            from studio.domain import blank
            from studio.engine import DICT, EXAMPLE, spec

            text, style, args = (
                spec(EXAMPLE["text"], DICT)["spoken_text"],
                EXAMPLE["description"],
                blank()["params"],
            )
        call = functools.partial(tts.generate_voice_design, text=text, instruct=style, **args)
    f4 = CheckedF4(tts) if a.checked else Aligned(tts, vector=a.vector)
    label = "checked_grouped" if a.checked else "aligned_gemv" if a.vector else "aligned"
    rows = []
    schedule = [("aligned", seed) for seed in ref]
    seed = next(iter(ref))
    if a.compare:
        schedule.extend([("pred_graph", seed), ("official", seed)])
    schedule.append(("aligned", seed))
    for backend, seed in schedule:
        ctx = (
            f4
            if backend == "aligned"
            else predictor_backend(tts, rev)
            if backend == "pred_graph"
            else qtt.graph_backend(tts, backend="official")
        )
        with ctx as sel:
            s = sel.stats
            n = s.get("replays", 0)
            checks = s.get("frame_checks", 0)
            row, _ = probe.measure(tts, call, seed, rf)
            row.update(
                backend=label if backend == "aligned" else backend,
                rng=probe.digest(torch.cuda.get_rng_state().numpy()),
                replays=s.get("replays", 0) - n,
                fallbacks=list(s.get("fallbacks", [])),
                capture_ms=dict(s.get("capture_ms", {})),
                grows=s.get("grows", 0),
            )
            if a.checked and backend == "aligned":
                row["checks"] = s["frame_checks"] - checks
                if not row["checks"]:
                    raise RuntimeError("missing frame check")
        match = all(
            row[k] == ref[seed][k]
            for k in ("codec_sha256", "pcm_f32_sha256", "rng", "rate", "frames", "samples")
        )
        row.update(exact=match)
        rows.append(row)
        report = {"case": a.case, "revision": rev, "rows": rows}
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, indent=2) + "\n", "utf8")
        print(
            backend,
            seed,
            row["frames"],
            match,
            row["replays"],
            round(row["generation_s"], 3),
            row["fallbacks"],
            flush=True,
        )
        if not match or row["fallbacks"] or row["replays"] != (0 if backend == "official" else row["frames"]):
            raise RuntimeError("parity or replay failure")


if __name__ == "__main__":
    main()
