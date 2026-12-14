#!/usr/bin/env python
"""clean_reference_check.py — no-CLI environment health check.

Two back-to-back vd_short seed101 generations (static_eager), NO Radeon dev-driver
attach. Compares both records against the frozen PR#7 reference hashes to decide
whether the TDR aftermath alone explains the profiling-session drift.
"""
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

REF = {"codes_sha256": "6fdf78311d57e67ac02c926a8efd1d5a6be27fcad3ba477d9f1bb68bece5f99d",
       "pcm_sha256": "6c18ca46a05a1cf652a63316a09df353f881f69d0edae4b377b78c90781a469f"}


def main():
    from datetime import datetime

    def mark(m):
        print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {m}", flush=True)

    from qwen3_tts_rocm import loader
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention, hard_exit

    mark("BEGIN")
    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    mark(f"LOADED platform={plat}")
    rt = GraphRuntime(tts, "static_eager")
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    out = {"schema": "qtt-rgp/clean-check/1.0", "records": []}
    for i, tag in enumerate(["g1", "g2"]):
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, "static_eager", rt=rt,
                                        instruct=b0.ASSETS["voice_description_v4_0"])
        ok_c = r["codes_sha256"] == REF["codes_sha256"]
        ok_p = r["pcm_sha256"] == REF["pcm_sha256"]
        r.update({"tag": tag, "codes_match_ref": ok_c, "pcm_match_ref": ok_p,
                  "eos_in_codes": r["eos_in_codes"]})
        out["records"].append(r)
        mark(f"GEN {tag}: wall={r['wall_s']} frames={r['frames']} eos={r['eos_in_codes']} "
             f"codes_ok={ok_c} pcm_ok={ok_p} codes={r['codes_sha256'][:12]}")
    out["verdict"] = "MATCH" if all(r["codes_match_ref"] and r["pcm_match_ref"] for r in out["records"]) else "DRIFT"
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "clean_reference_check_result.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)
    mark(f"VERDICT {out['verdict']}")
    hard_exit(0)


if __name__ == "__main__":
    main()
