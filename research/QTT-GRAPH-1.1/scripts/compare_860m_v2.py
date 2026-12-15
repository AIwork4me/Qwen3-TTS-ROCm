"""Measure the same F01 A waveform on one model, with separate first calls per path."""

import argparse
import functools
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import probe_studio as probe
import qtt_runtime as qtt
import torch
from qtt_runtime import fused_860m
from qwen_tts import Qwen3TTSModel
from studio.domain import blank
from studio.engine import DICT, EXAMPLE, spec


def now():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    control = json.loads((Path(__file__).resolve().parents[1] / "evidence/gfx1152-f2/f01.json").read_text())
    ref = next(r for r in control["rows"] if r["backend"] == "official")
    qtt.ensure_runnable_attention()
    rev = control["revision"]
    tts = Qwen3TTSModel.from_pretrained(
        str(Path(os.environ["VDS_MODELS"]) / rev),
        device_map="cuda:0",
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    call = functools.partial(
        tts.generate_voice_design,
        text=spec(EXAMPLE["text"], DICT)["spoken_text"],
        instruct=EXAMPLE["description"],
        **blank()["params"],
    )
    tokenizer = tts.model.speech_tokenizer
    original = tokenizer.decode
    elapsed = []

    def decode(*a, **kw):
        start = now()
        result = original(*a, **kw)
        elapsed.append(now() - start)
        return result

    rows = []
    begin = now()
    with fused_860m.backend(tts, rev) as sel, patch.object(tokenizer, "decode", decode):
        setup = now() - begin
        s = sel.stats
        if s.get("profile") != "860m-f4-v2":
            raise RuntimeError(sel.reason)
        print("setup", setup, flush=True)
        for phase, use in [
            ("first", True),
            ("first", False),
            ("pair1", False),
            ("pair1", True),
            ("pair2", True),
            ("pair2", False),
        ]:
            if use:
                sel.runtime.install()
            else:
                sel.runtime.remove()
                sel.runtime.decode_ready = False
            keys = ["immediate_convs", "replays", "frame_checks"]
            before = {k: s[k] for k in keys}
            row, _ = probe.measure(tts, call, ref["seed"], 0)
            counts = {k: s[k] - before[k] for k in keys}
            row.update(
                phase=phase,
                backend="v2" if use else "official",
                rng=probe.digest(torch.cuda.get_rng_state().numpy()),
                cpu_rng=probe.digest(torch.get_rng_state().numpy()),
                decode_s=elapsed[-1],
                fallbacks=s["fallbacks"].copy(),
                **counts,
            )
            row["exact"] = all(
                row[k] == ref[k]
                for k in ["codec_sha256", "pcm_f32_sha256", "frames", "rate", "samples", "rng"]
            ) and (not rows or row["cpu_rng"] == rows[0]["cpu_rng"])
            rows.append(row)
            result = {
                "revision": rev,
                "setup_s": setup,
                "overlapped_handle_s": s["decoder_setup"],
                "rows": rows,
            }
            args.out.write_text(json.dumps(result, indent=2) + "\n", "utf8")
            print(
                phase,
                use,
                row["exact"],
                row["generation_s"],
                row["decode_s"],
                counts,
                row["fallbacks"],
                flush=True,
            )
            if (
                not row["exact"]
                or row["fallbacks"]
                or counts["frame_checks"] != int(use)
                or counts["replays"] != row["frames"] * int(use)
                or counts["immediate_convs"] != 8 * int(use)
            ):
                raise RuntimeError("parity, dispatch or guard failure")


if __name__ == "__main__":
    main()
