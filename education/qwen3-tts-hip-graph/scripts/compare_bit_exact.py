#!/usr/bin/env python
"""compare_bit_exact.py — PUB08 independent re-verification from disk (no GPU).

Reads arrays/*.npy + audio WAVs back and re-checks byte identity, writes
data/pcm_difference.json. Independent of the generation run.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.dirname(HERE)
ARR = os.path.join(PUB, "arrays")
AUD = os.path.join(PUB, "audio")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    oc = np.load(os.path.join(ARR, "official_codec_tokens.npy"))
    gc = np.load(os.path.join(ARR, "graph_codec_tokens.npy"))
    op_ = np.load(os.path.join(ARR, "official_native_pcm.npy"))
    gp_ = np.load(os.path.join(ARR, "graph_native_pcm.npy"))
    d = op_.astype(np.float64) - gp_.astype(np.float64)
    out = {
        "schema": "qtt-pub/pcm-difference/1.0",
        "sample_count": int(op_.shape[0]),
        "dtype": str(op_.dtype),
        "nonzero_difference_samples": int(np.count_nonzero(d)),
        "max_abs_difference": float(np.abs(d).max()),
        "mean_abs_difference": float(np.abs(d).mean()),
        "tokens_shape": list(oc.shape), "tokens_dtype": str(oc.dtype),
        "token_mismatch_count": int((oc != gc).sum()),
        "official_pcm_sha256": sha(os.path.join(ARR, "official_native_pcm.npy")),
        "graph_pcm_sha256": sha(os.path.join(ARR, "graph_native_pcm.npy")),
        "official_tokens_sha256": sha(os.path.join(ARR, "official_codec_tokens.npy")),
        "graph_tokens_sha256": sha(os.path.join(ARR, "graph_codec_tokens.npy")),
        "official_wav_sha256": sha(os.path.join(AUD, "official_demo.wav")),
        "graph_wav_sha256": sha(os.path.join(AUD, "hip_graph_demo.wav")),
        "wav_files_bit_identical": sha(os.path.join(AUD, "official_demo.wav"))
        == sha(os.path.join(AUD, "hip_graph_demo.wav")),
        "verdict": "BIT_EXACT" if (np.count_nonzero(d) == 0 and (oc != gc).sum() == 0) else "MISMATCH",
    }
    with open(os.path.join(PUB, "data", "pcm_difference.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
