#!/usr/bin/env python
"""diag_twograph.py — why is the two-graph composition (predictor graph replay + step-only
graph replay) not bit-exact while fused_single, pred_graph and talker_graph are?
Variant X: H2 loop + the pred_graph wrapper installed on code_predictor.generate
           (predictor graph replayed from the official call site inside the H2 loop)
Variant Y: the lean full_graph loop as implemented (pred.replay from GraphRuntime._loop)
Also prints the generation config of the predictor runner used by each.

Output: research/QTT-GRAPH-1.0/evidence/r3/twograph_diag.json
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
    N = 8
    tr = run_official(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)
    off = tr["codes"].cpu()

    def same(c):
        c = c.cpu()
        return bool(c.shape == off.shape and torch.equal(c, off)), int((c[:, 0] == off[:len(c), 0]).sum())

    # X: H2 loop + pred_graph wrapper
    rt2 = GraphRuntime(tts, "pred_graph")
    rt2.install()
    with GraphRuntime(tts, "talker_graph", hint_frames=N) as rt:
        cx = generate(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)[0]
        cfgs = {str(k): {n: getattr(v.generation_config, n, None) for n in ("do_sample", "temperature", "top_k", "top_p")}
                for k, v in rt2._pred.items()}
        res["X_h2loop_plus_pred_graph_wrapper"] = {"equal_official": same(cx), "pred_cfg": cfgs,
                                                   "h2_stats": {k: rt.stats[k] for k in ("replays", "lean_frames")}}
    rt2.remove()
    print("X", json.dumps(res["X_h2loop_plus_pred_graph_wrapper"]), flush=True)
    # Y: lean full_graph loop
    with GraphRuntime(tts, "full_graph", hint_frames=N) as rt:
        cy = generate(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)[0]
        cfgs = {str(k): {n: getattr(v.generation_config, n, None) for n in ("do_sample", "temperature", "top_k", "top_p")}
                for k, v in rt._pred.items()}
        res["Y_lean_full_graph"] = {"equal_official": same(cy), "pred_cfg": cfgs,
                                    "stats": {k: rt.stats[k] for k in ("replays", "graph_frames", "grows")},
                                    "pred_keys": [list(v._graphs.keys()) for v in rt._pred.values()]}
    print("Y", json.dumps(res["Y_lean_full_graph"]), flush=True)
    # Z: lean full_graph loop but the FIRST frame through H1's call site: not possible; instead
    #    check whether pred.replay equals eager for the traced frame-0 input inside this process
    with GraphRuntime(tts, "full_graph", hint_frames=N) as rt:
        generate(tts, text=text, instruct=instruct, max_new_tokens=N, seed=101)
        pred = next(iter(rt._pred.values()))
        ie = tr["pred_frames"][0]["inputs_embeds"]
        torch.manual_seed(3)
        e = pred.run_eager(ie)[0].clone()
        torch.manual_seed(3)
        g = pred.replay(ie)[0].clone()
        res["Z_pred_replay_vs_eager_traced_input"] = {"equal": bool(torch.equal(e, g)), "eager": e.tolist(), "graph": g.tolist()}
    print("Z", json.dumps(res["Z_pred_replay_vs_eager_traced_input"]), flush=True)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "twograph_diag.json"), "w", encoding="utf-8"), indent=1, default=str)
    return 0


if __name__ == "__main__":
    hard_exit(main())
