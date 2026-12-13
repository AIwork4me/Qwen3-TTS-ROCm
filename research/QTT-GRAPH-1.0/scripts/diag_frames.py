#!/usr/bin/env python
"""diag_frames.py — per-frame comparison of every graph backend with the traced official
trajectory (official attention inside the talker step graph): for each frame, the talker
token (cb0) and how many of the 15 predictor tokens are equal.

Output: research/QTT-GRAPH-1.0/evidence/r3/frames_diag.json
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
from qtt.trace import run_official  # noqa: E402
from verify_graph import generate  # noqa: E402


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    N = 12
    tr = run_official(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)
    off = tr["codes"].cpu()
    res["official_frames"] = off.tolist()
    for backend in ("lean_eager", "pred_graph", "talker_graph", "full_graph", "hybrid"):
        rows = []
        for rep in range(2):
            with GraphRuntime(tts, backend, hint_frames=N) as rt:
                codes = generate(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)[0].cpu()
            per = []
            for k in range(len(codes)):
                a, e = codes[k].tolist(), off[k].tolist() if k < len(off) else []
                per.append({"cb0": a[0], "cb0_official": e[0] if e else None,
                            "pred_equal": sum(x == y for x, y in zip(a[1:], e[1:])) if e else None})
            rows.append({"codes_equal_official": bool(codes.shape == off.shape and torch.equal(codes, off)),
                         "per_frame": per, "stats": {k: rt.stats[k] for k in ("replays", "graph_frames", "lean_frames", "grows")}})
        res[backend] = {"deterministic": bool(torch.equal(
            torch.tensor([r["per_frame"][k]["cb0"] for k in range(len(r["per_frame"]))]) if False else torch.zeros(1),
            torch.zeros(1))) and json.dumps(rows[0]["per_frame"]) == json.dumps(rows[1]["per_frame"]),
            "codes_equal_official": rows[0]["codes_equal_official"], "rep1_equal_official": rows[1]["codes_equal_official"],
            "runs": rows}
        r = rows[0]
        print(backend, "equal_official", r["codes_equal_official"], "rep1", rows[1]["codes_equal_official"],
              [(p["cb0"], p["cb0_official"], p["pred_equal"]) for p in r["per_frame"]], flush=True)
        json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "frames_diag.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
