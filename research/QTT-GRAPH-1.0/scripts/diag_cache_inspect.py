#!/usr/bin/env python
"""diag_cache_inspect.py — what is in the StaticCache rows the mask hides, and does it leak?
(NaN-poisoning of masked rows was tried once and hangs the GPU multinomial kernel: not repeated.)
Runs full_graph+GQA twice, inspects K/V (inf / nan / magnitude) after each run, then
zero-fills / NaN-poisons only the masked rows and re-runs.

Output: research/QTT-GRAPH-1.0/evidence/r3/cache_inspect.json
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, hard_exit, ensure_runnable_attention  # noqa: E402
from verify_graph import generate  # noqa: E402

FRAMES, SEED = 24, 101


def same(a, b):
    return bool(a.shape == b.shape and torch.equal(a, b))


def first_div(a, b):
    n = min(a.shape[0], b.shape[0])
    return next((i for i in range(n) if not torch.equal(a[i], b[i])), None) if n else 0


def inspect(rn):
    out = []
    for l, layer in enumerate(rn.cache.layers[:3]):
        for name, t in (("k", layer.keys), ("v", layer.values)):
            out.append({"layer": l, "t": name, "inf": int(torch.isinf(t).sum()), "nan": int(torch.isnan(t).sum()),
                        "absmax": float(t.float().abs().max()),
                        "row_absmax_head": [round(float(t[0, :, i].float().abs().max()), 2) for i in (0, 263, 264, 288, 289, 300, 400, 511)]})
    return out


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    def g():
        return generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]

    rt = GraphRuntime(tts, "full_graph", step_attention="gqa", allow_gqa=True).install()  # research only (QGC07)
    a = g()
    rn = next(iter(rt._runners.values()))
    res["after_A"] = inspect(rn)
    b = g()
    res["B_vs_A"] = first_div(b, a)
    res["after_B"] = inspect(rn)
    with torch.no_grad():
        for l in rn.cache.layers:
            l.keys[:, :, 265:] = 0; l.values[:, :, 265:] = 0
    c = g()
    res["C_zero_rows_ge_l0p1_vs_A"] = first_div(c, a)
    print("gqa:", json.dumps({k: res[k] for k in ("B_vs_A", "C_zero_rows_ge_l0p1_vs_A")}), flush=True)
    rt.remove()
    # same with the official attention for contrast
    rt = GraphRuntime(tts, "full_graph", step_attention="official").install()
    a2 = g(); b2 = g()
    res["official_B_vs_A"] = first_div(b2, a2)
    rn = next(iter(rt._runners.values()))
    res["official_after_B"] = inspect(rn)
    rt.remove()
    print(json.dumps(res, indent=1)[:6000], flush=True)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "cache_inspect.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
