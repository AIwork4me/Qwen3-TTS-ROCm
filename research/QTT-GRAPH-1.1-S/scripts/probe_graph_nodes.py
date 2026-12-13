"""probe_graph_nodes.py — QTT-GRAPH-1.1-S / QTS06 §9.4: graph node counts.

Mission QTS06 requires distinguishing host launch count / GPU kernel count / graph node count /
replay count. Historical graph_cost.json has nodes_total=null (the .dot debug dump failed on a
temp-path issue). This probe retries the dump with an explicit absolute path into the mission
evidence dir and counts nodes; if the ROCm build still refuses, the failure is recorded and the
kernel-per-frame estimate from kernel_cost.json remains the documented proxy.

Output: research/QTT-GRAPH-1.1-S/evidence/qts06_graph_nodes.json (+ .dot if it works)
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, PredictorRunner, TalkerStepRunner, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts06_graph_nodes.json")


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13"}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    pred = PredictorRunner(tk.code_predictor, {"max_new_tokens": tk.config.num_code_groups - 1,
                                               "do_sample": True, "top_p": 1.0, "top_k": 50,
                                               "temperature": 0.9})
    pred.build()
    runner = TalkerStepRunner(tk, 512, pred, attn="official").build()

    def dump(g, name):
        p = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", f"qts06_{name}.dot")
        try:
            g.debug_dump(p)
            txt = open(p, encoding="utf-8", errors="replace").read()
            n_nodes = txt.count("Node")
            return {"dot": os.path.basename(p), "nodes_counted": n_nodes, "dot_bytes": len(txt)}
        except Exception as e:  # noqa: BLE001
            return {"error": f"{type(e).__name__}: {e}"}

    res["predictor_graph_15steps"] = dump(pred._graphs["sample"], "pred_graph")
    res["fused_step_cap512"] = dump(runner.graph, "fused_cap512")
    res["capture_ms"] = {"predictor": pred.capture_ms, "fused_cap512": runner.capture_ms}
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res, indent=1, default=str), flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
