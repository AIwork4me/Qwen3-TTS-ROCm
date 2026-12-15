#!/usr/bin/env python
"""diag_determinism.py — QTT-GRAPH-1.0 / minimal repro for a non-determinism found by T8.

talker_graph / full_graph produced different codes for two same-seed generations, while
pred_graph and the official path are deterministic. Separate the possible causes:

  fresh runtime (graph captured inside the first request)  vs  reused runtime
  official attention inside the step graph                 vs  GQA attention
  runner buffers explicitly zeroed between requests        vs  left as they are

Output: research/QTT-GRAPH-1.0/evidence/r3/determinism_diag.json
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

FRAMES, SEED = 31, 101


def same(a, b):
    return bool(a.shape == b.shape and torch.equal(a, b))


def first_div(a, b):
    n = min(a.shape[0], b.shape[0])
    return next((i for i in range(n) if int(a[i, 0]) != int(b[i, 0])), None) if n else 0


def zero_buffers(rt):
    for r in rt._runners.values():
        r.cache.layers and [ (l.keys.zero_(), l.values.zero_()) for l in r.cache.layers ]
        r.trail.zero_(); r.codes.zero_(); r.hid.zero_(); r.hidden.zero_(); r.seq_in.zero_()


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "frames": FRAMES, "seed": SEED}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    off = [generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0] for _ in range(3)]
    res["official_deterministic"] = [same(off[0], off[1]), same(off[1], off[2])]
    print("official deterministic", res["official_deterministic"], flush=True)

    for sa in ("official", "gqa"):
        for backend in ("talker_graph", "full_graph"):
            out = {}
            rt = GraphRuntime(tts, backend, step_attention=sa, allow_gqa=(sa == "gqa")).install()  # reused across A, B, C
            a = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]
            b = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]
            zero_buffers(rt)
            c = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]
            st1 = json.loads(json.dumps(rt.stats, default=str))
            rt.remove()
            del rt
            torch.cuda.empty_cache()
            d = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]  # NO graph
            rt2 = GraphRuntime(tts, backend, step_attention=sa, allow_gqa=(sa == "gqa")).install()  # second fresh runtime
            e = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]
            f = generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]
            st2 = json.loads(json.dumps(rt2.stats, default=str))
            rt2.remove()
            out = {"A_fresh_capture_in_request_vs_official": same(a, off[0]), "A_first_div": first_div(a, off[0]),
                   "A_vs_B_reused": same(a, b), "B_vs_C_after_zero": same(b, c), "A_vs_C": same(a, c),
                   "E_fresh2_vs_official": same(e, off[0]), "E_vs_A": same(e, a), "E_vs_F_reused": same(e, f),
                   "D_no_graph_equals_official": same(d, off[0]),
                   "shapes": [list(x.shape) for x in (a, b, c, e, f)],
                   "graph_replays_A_B_C": st1["replays"], "graph_replays_E_F": st2["replays"],
                   "fallbacks": st1["fallbacks"] + st2["fallbacks"]}
            res[f"{backend}_{sa}"] = out
            print(backend, sa, json.dumps(out), flush=True)
    os.makedirs(os.path.join(MISSION, "evidence", "r3"), exist_ok=True)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "determinism_diag.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
