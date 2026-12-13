"""verify_provenance_repro.py — QTT-GRAPH-1.1-S-FINAL / FINAL00 minimal supplementary
verification: the FINAL delivered source (branch HEAD at run time) must reproduce the formal
evidence outputs byte-for-byte.

One official (B1) and one full_graph (F4) generation on the preregistered vd_short workload
(text casting_short_vd, F01 V4.0 description, seed 101, official default max_new_tokens).
Their codes_sha256 + pcm_sha256 + frames + sr + eos must equal the corresponding records of
the formal matrix (q0..q4) — which are themselves identical across all 5 processes.

Output: research/QTT-GRAPH-1.1-S/evidence/final00_provenance_repro.json (+ .log)
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
import bench_b0 as b0  # noqa: E402
import bench_h2h as h2h  # noqa: E402
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "final00_provenance_repro.json")


def main() -> int:
    git_head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO, capture_output=True, text=True).stdout.strip()
    src_files = {}
    for rel in ("qtt/core.py", "qtt/select.py", "qtt/attention.py", "qtt/__init__.py", "scripts/bench_h2h.py"):
        p = os.path.join(MISSION, rel)
        src_files[f"research/QTT-GRAPH-1.0/{rel}"] = hashlib.sha256(open(p, "rb").read()).hexdigest()[:16]
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-14", "git_head": git_head,
           "source_sha256_16": src_files,
           "scenario": "vd_short / casting_short_vd / F01 V4.0 / seed 101 / official default max_new_tokens"}

    tts = loader.load("voice-design")
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    rt = GraphRuntime(tts, "full_graph")
    rec_g, wav_g, sr_g, c_g = h2h.run_one(tts, "vd", text, 101, "full_graph", rt=rt, instruct=instruct)
    rec_o, wav_o, sr_o, c_o = h2h.run_one(tts, "vd", text, 101, "official", instruct=instruct)

    # reference: the formal matrix records of the same scenario+seed (identical across q0..q4)
    ref = {}
    for f in sorted(glob.glob(os.path.join(MISSION, "benchmark", "h2h_voice-design_sdpa_math_q[0-4].json"))):
        d = json.load(open(f, encoding="utf-8"))
        for r in d["records"]:
            if r["scenario"] == "vd_short" and r["seed"] == 101:
                ref.setdefault(r["backend"], set()).add(
                    (r["codes_sha256"], r["pcm_sha256"], r["frames"], r["sr"], r["eos_in_codes"]))
    assert all(len(v) == 1 for v in ref.values()), "matrix records of seed101 differ across processes?!"

    def matches(rec, backend):
        want = next(iter(ref[backend]))
        return {"codes_sha256": rec["codes_sha256"] == want[0], "pcm_sha256": rec["pcm_sha256"] == want[1],
                "frames": rec["frames"] == want[2], "sr": rec["sr"] == want[3],
                "eos_in_codes": rec["eos_in_codes"] == want[4]}

    res["final_head_official_vs_matrix"] = matches(rec_o, "official")
    res["final_head_full_graph_vs_matrix"] = matches(rec_g, "full_graph")
    res["final_head_official_vs_final_head_graph"] = {
        "codes": rec_o["codes_sha256"] == rec_g["codes_sha256"], "pcm": rec_o["pcm_sha256"] == rec_g["pcm_sha256"]}
    res["replay_counters"] = {"replays": rt.stats["replays"], "graph_frames": rt.stats["graph_frames"],
                              "fallbacks": list(rt.stats["fallbacks"])}
    res["verdict"] = (all(res["final_head_official_vs_matrix"].values())
                      and all(res["final_head_full_graph_vs_matrix"].values())
                      and all(res["final_head_official_vs_final_head_graph"].values()))
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: res[k] for k in ("final_head_official_vs_matrix", "final_head_full_graph_vs_matrix",
                                          "final_head_official_vs_final_head_graph", "verdict")}, indent=1), flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
