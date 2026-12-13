#!/usr/bin/env python
"""bench_graphs.py — QTT-GRAPH-1.0 / R3+R4: true cost of each captured graph on
Windows gfx1100, split into CPU launch time (the `graph.replay()` call itself) and
GPU wall time (after synchronize), plus node counts when the runtime can dump them.

(the whole-graph rows at the end of bench_kernels.py are INVALID: a captured graph
must not be replayed inside another capture; this script times the real graphs.)

Usage: .venv/Scripts/python.exe bench_graphs.py
Output: research/QTT-GRAPH-1.0/evidence/r3/graph_cost.json
"""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import BUCKETS, GraphRuntime, PredictorRunner, TalkerStepRunner, ensure_runnable_attention  # noqa: E402

EV = os.path.join(MISSION, "evidence", "r3")
GEN = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9,
           output_hidden_states=True, return_dict_in_generate=True)


def node_count(g) -> dict:
    """hipGraph dot dump (if this build exposes it); count nodes by type."""
    try:
        p = os.path.join(tempfile.gettempdir(), f"qtt_graph_{time.time_ns()}.dot")
        g.debug_dump(p)
        txt = open(p, encoding="utf-8", errors="replace").read()
        os.remove(p)
        return {"nodes_total": len(re.findall(r'\bstyle\s*=', txt)) or txt.count("->"),
                "kernel_nodes": len(re.findall(r"kernel", txt, flags=re.I)),
                "memcpy_nodes": len(re.findall(r"memcpy", txt, flags=re.I)),
                "dot_bytes": len(txt)}
    except Exception as e:  # noqa: BLE001
        return {"nodes_total": None, "error": f"{type(e).__name__}: {e}"[:200]}


def split(g, n=30) -> dict:
    g.replay()
    torch.cuda.synchronize()
    cpu = wall = 0.0
    for _ in range(n):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        g.replay()
        t1 = time.perf_counter()
        torch.cuda.synchronize()
        t2 = time.perf_counter()
        cpu += t1 - t0
        wall += t2 - t0
    return {"cpu_launch_ms": round(cpu * 1e3 / n, 3), "wall_ms": round(wall * 1e3 / n, 3),
            "gpu_bound": bool(wall - cpu > 0.5 * wall)}


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "torch": torch.__version__, "graphs": {}}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    m0 = torch.cuda.memory_allocated()

    pr = PredictorRunner(tk.code_predictor, GEN)
    t0 = time.perf_counter()
    pr.build(False)
    cap = (time.perf_counter() - t0) * 1e3
    pr.in_buf.normal_()
    res["graphs"]["predictor_frame_15_steps"] = {"capture_ms": round(cap, 1), **split(pr._graphs["sample"]),
                                                 "pool_mb": round((torch.cuda.memory_allocated() - m0) / 2**20, 1),
                                                 **node_count(pr._graphs["sample"])}
    print(json.dumps(res["graphs"]["predictor_frame_15_steps"]), flush=True)

    for cap_len in (512, 1024, 2048, 4096, 8192):
        row = {}
        for fused in (False, True):
            m = torch.cuda.memory_allocated()
            rn = TalkerStepRunner(tk, cap_len, pr if fused else None)
            t0 = time.perf_counter()
            rn.build()
            rn.ctrl[1] = 300
            rn.l0.fill_(264)
            rn.t_max.fill_(1)
            row["fused" if fused else "step"] = {
                "capture_ms": round((time.perf_counter() - t0) * 1e3, 1),
                "graph_pool_mb": round((torch.cuda.memory_allocated() - m) / 2**20, 1),
                **split(rn.graph), **node_count(rn.graph)}
            print(cap_len, fused, json.dumps(row["fused" if fused else "step"]), flush=True)
            del rn
        res["graphs"][f"cap{cap_len}"] = row
        with open(os.path.join(EV, "graph_cost.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1)
    res["memory"] = {"allocated_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
                     "peak_reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
    with open(os.path.join(EV, "graph_cost.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    print(json.dumps(res["memory"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
