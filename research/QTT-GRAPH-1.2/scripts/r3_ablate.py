#!/usr/bin/env python
"""r3_ablate.py - QTT-GRAPH-1.2 / R3-06 single-factor ablations.

Each run keeps the computation identical (same reference output is asserted) and changes exactly
one runtime knob:

  --ablate none     reference behaviour of that backend
  --ablate sync1    force torch.cuda.synchronize() after EVERY CUDAGraph.replay (F4/F3/F2)
  --ablate sync10   force a synchronize every 10 replays
  --ablate nosync   (F1 only) no-op: F1 has no graph to synchronize

The purpose is to separate "graph replay removes host-side submission stalls" from "graph replay
makes kernels faster": if the graph replay is forced to wait for the GPU after every frame, the
measured time must converge back towards the eager backends, which can only happen if the win
came from host/GPU overlap, not from kernel speed.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, M10); sys.path.insert(0, os.path.join(M10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ablation"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "talker_graph": "F3",
         "full_graph": "F4"}


def mark(m):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(LABEL))
    ap.add_argument("--ablate", default="none", choices=["none", "sync1", "sync10"])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    from qwen3_tts_rocm import loader
    import torch
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention

    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    rt = None if a.backend == "official" else GraphRuntime(tts, a.backend)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    res = {"schema": "qtt-graph-1.2/ablation/1.0", "backend": a.backend, "label": LABEL[a.backend],
           "ablate": a.ablate, "tag": a.tag, "started_at": datetime.now().isoformat(timespec="seconds"),
           "platform": str(plat), "torch": torch.__version__, "hip": torch.version.hip,
           "gpu": torch.cuda.get_device_name(0), "records": []}
    undo = None
    if a.ablate != "none" and a.backend != "official":
        orig = torch.cuda.CUDAGraph.replay
        counter = {"n": 0}
        every = 1 if a.ablate == "sync1" else 10

        def replay(self, *x, **k):
            r = orig(self, *x, **k)
            counter["n"] += 1
            if counter["n"] % every == 0:
                torch.cuda.synchronize()
            return r
        torch.cuda.CUDAGraph.replay = replay
        undo = lambda: setattr(torch.cuda.CUDAGraph, "replay", orig)
    try:
        warm, _w, _s, _c = h2h.run_one(tts, "vd", text, 777, a.backend, rt=rt, instruct=instruct,
                                       max_new_tokens=48)
        mark(f"WARMUP {warm['wall_s']}s")
        for i in range(a.reps):
            r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt, instruct=instruct)
            r["rep"] = i
            res["records"].append(r)
            mark(f"GEN {i} wall={r['wall_s']} frames={r['frames']} codes={r['codes_sha256'][:12]}")
    finally:
        if undo:
            undo()
    json.dump(res, open(os.path.join(OUT, f"ablate_{a.backend}_{a.ablate}_{a.tag}.json"), "w",
                        encoding="utf-8"), indent=1)
    mark("WROTE")
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
