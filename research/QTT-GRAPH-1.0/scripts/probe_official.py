#!/usr/bin/env python
"""probe_official.py — QTT-GRAPH-1.0 / R2: first real end-to-end run of the
OFFICIAL qwen-tts path on Windows gfx1100 and a per-frame cost breakdown.

Platform facts established before this script (evidence/r1/sdpa_eager_diag.json):
both fused SDPA backends fail in plain eager mode on torch 2.12.0+rocm7.14.1,
so the loader default (attn_implementation="sdpa") cannot run and EVERY variant
here disables the fused backends process-wide (official PyTorch switches),
which also covers the speech tokenizer's internal SDPA calls.

Variants (--attn):
  eager     transformers eager attention for talker/predictor (fp32 softmax)
  sdpa_math transformers sdpa implementation, MATH backend only

Usage:
  .venv/Scripts/python.exe probe_official.py --attn eager --frames 48
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402

TEXT = "你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？"
INSTRUCT = ("A sophisticated female science documentary narrator in her early thirties, "
            "with a warm, silky, resonant mid-to-low register voice.")
OUT_DIR = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.0", "probe")
EV = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "evidence", "r2")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", choices=["eager", "sdpa_math"], required=True)
    ap.add_argument("--frames", type=int, default=48, help="max_new_tokens for the probe")
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()

    torch.backends.cuda.enable_flash_sdp(False)              # broken on this stack
    torch.backends.cuda.enable_mem_efficient_sdp(False)      # broken on this stack
    assert torch.backends.cuda.math_sdp_enabled()

    t0 = time.perf_counter()
    kw = {"attn_implementation": "eager"} if a.attn == "eager" else {}
    tts = loader.load("voice-design", **kw)
    load_s = time.perf_counter() - t0
    talker = tts.model.talker
    stats = {"talker_fwd": [], "pred_gen": []}

    orig_forward = talker.forward                        # bound method, captured before replacement

    @functools.wraps(orig_forward)
    def fwd(*args, **kwargs):                               # signature-preserving observer
        t = time.perf_counter()
        out = orig_forward(*args, **kwargs)
        stats["talker_fwd"].append(time.perf_counter() - t)
        n = len(stats["talker_fwd"])
        if n % 10 == 1:
            print(f"  step {n - 1:>4}: talker.forward {stats['talker_fwd'][-1] * 1e3:8.2f} ms "
                  f"(pred.generate {stats['pred_gen'][-1] * 1e3 if stats['pred_gen'] else 0:8.2f} ms)", flush=True)
        return out

    talker.forward = fwd
    orig_gen = talker.code_predictor.generate

    @functools.wraps(orig_gen)
    def gen(*args, **kwargs):
        t = time.perf_counter()
        r = orig_gen(*args, **kwargs)
        stats["pred_gen"].append(time.perf_counter() - t)
        return r

    talker.code_predictor.generate = gen

    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(a.seed)
    t1 = time.perf_counter()
    wavs, sr = tts.generate_voice_design(text=TEXT, instruct=INSTRUCT, language="auto",
                                         max_new_tokens=a.frames)
    wall = time.perf_counter() - t1
    wav = np.asarray(wavs[0], dtype=np.float32)
    n = len(stats["talker_fwd"])
    pre, dec = stats["talker_fwd"][0] * 1e3, [x * 1e3 for x in stats["talker_fwd"][1:]]
    pg = [x * 1e3 for x in stats["pred_gen"]]
    frames = int(round(len(wav) * 12.5 / sr))
    rec = {
        "attn": a.attn, "seed": a.seed, "max_new_tokens": a.frames, "load_s": round(load_s, 2),
        "talker_forward_calls": n, "frames_from_audio": frames, "audio_s": round(len(wav) / sr, 3),
        "wall_s": round(wall, 3), "prefill_ms": round(pre, 2),
        "decode_ms_median": round(float(np.median(dec)), 3), "decode_ms_p95": round(float(np.percentile(dec, 95)), 3),
        "pred_generate_ms_median": round(float(np.median(pg[1:])), 3) if len(pg) > 1 else None,
        "ms_per_frame_wall": round(wall * 1e3 / max(n - 1, 1), 3),
        "realtime_speed": round(len(wav) / sr / wall, 4), "rtf": round(wall / (len(wav) / sr), 4),
        "vram_peak_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "wav_peak": round(float(np.abs(wav).max()), 4), "wav_rms": round(float(np.sqrt((wav ** 2).mean())), 5),
        "wav_sha256_samples": __import__("hashlib").sha256(wav.tobytes()).hexdigest()[:16],
    }
    os.makedirs(OUT_DIR, exist_ok=True)
    os.makedirs(EV, exist_ok=True)
    sf.write(os.path.join(OUT_DIR, f"probe_{a.attn}.wav"), wav, sr)
    json.dump(rec, open(os.path.join(EV, f"probe_{a.attn}.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(rec, indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
