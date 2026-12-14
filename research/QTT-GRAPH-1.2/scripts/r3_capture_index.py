#!/usr/bin/env python
"""r3_capture_index.py - QTT-GRAPH-1.2 / R3-03 profile index + ROI alignment.

Builds capture/F4_PROFILE_INDEX.json from capture_attempts.jsonl, the target json and the
CLI/target logs. For every captured trace it records:
  * byte size + SHA256, container magic
  * the process identity that produced it (pid, backend, codes/pcm SHA256, frames, EOS)
  * the ARM instant (wall clock) parsed from the controller marks
  * GENERATION_START / GENERATION_END (wall clock) parsed from the target log
  * the ROI window in generation time (arm - gen_start) and in frame index, derived from the
    per-frame host timeline of that same run (frames_host)
  * frame-level coverage: which frames' host spans overlap the capture window
Nothing here is inferred beyond what those two clocks can support; the residual uncertainty
(trigger-to-arm latency and frame classification) is stated per record.
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
CAP = os.path.abspath(os.path.join(HERE, "..", "capture"))
REF_HASH = "7de7a0ea73da5dc788471d24f2b2410eb66c92f99c1410078476f3f9f6a4690f"
ISO = re.compile(r"\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d\.\d+)\]")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ts(s):
    return datetime.fromisoformat(s).timestamp()


def parse_target_log(p):
    """GENERATION_START / GENERATION_END wall-clock instants from the target's own log."""
    out = {}
    if not os.path.exists(p):
        return out
    for ln in open(p, encoding="utf-8", errors="replace"):
        m = ISO.search(ln)
        if not m:
            continue
        if "GENERATION_START (barrier released)" in ln or ln.rstrip().endswith("GENERATION_START"):
            out.setdefault("generation_start", ts(m.group(1)))
        if "GENERATION_END" in ln:
            out["generation_end"] = ts(m.group(1))
        if "MODEL_READY" in ln:
            out.setdefault("model_ready", ts(m.group(1)))
    return out


def main():
    rows = [json.loads(l) for l in open(os.path.join(CAP, "capture_attempts.jsonl"), encoding="utf-8")]
    index = {"schema": "qtt-graph-1.2/profile-index/1.0", "experiment": "QTT-GRAPH-1.2-R3",
             "generated_at": datetime.now().isoformat(timespec="seconds"),
             "reference_codes_sha256": REF_HASH, "profiles": [], "attempts": []}
    for r in rows:
        rec = {"attempt": r.get("attempt"), "variant": r.get("variant"), "mode": r.get("mode"),
               "verdict": r.get("verdict"), "window": r.get("window"), "sqtt": r.get("sqtt"),
               "trace_bytes": r.get("trace_bytes"), "trace_sha256": r.get("trace_sha256"),
               "result_code": r.get("result_code"), "cli_exit": r.get("cli_exit")}
        index["attempts"].append(rec)
        if rec["verdict"] != "CAPTURED" or not r.get("trace_exists"):
            continue
        p = os.path.abspath(r.get("out_path") or os.path.join(CAP, "raw", r["attempt"] + ".rgp"))
        if not os.path.exists(p):
            continue
        tgt = {}
        if r.get("target_json") and os.path.exists(os.path.join(HERE, "..", "..", "..", r["target_json"])):
            tgt = json.load(open(os.path.join(HERE, "..", "..", "..", r["target_json"]), encoding="utf-8"))
        tl = parse_target_log(os.path.join(HERE, "..", "..", "..", r["target_log"])) if r.get("target_log") else {}
        arm_wall = (r.get("marks") or {}).get("RGP_CAPTURE_ARMED", {}).get("t_wall")
        req_wall = (r.get("marks") or {}).get("RGP_CAPTURE_REQUESTED", {}).get("t_wall")
        prof = {"attempt": r["attempt"], "variant": r.get("variant"), "path": p,
                "bytes": os.path.getsize(p), "sha256": sha256_file(p),
                "magic": open(p, "rb").read(8).decode("latin1"),
                "backend": r.get("backend"), "label": {"full_graph": "F4"}.get(r.get("backend"), r.get("backend")),
                "window_dispatches_requested": r.get("window"), "sqtt_buffer": r.get("sqtt"),
                "target": {"pid": tgt.get("pid"), "frames": tgt.get("record", {}).get("frames"),
                           "codes_sha256": tgt.get("record", {}).get("codes_sha256"),
                           "pcm_sha256": tgt.get("record", {}).get("pcm_sha256"),
                           "eos": tgt.get("record", {}).get("eos_in_codes"),
                           "wall_s": tgt.get("record", {}).get("wall_s"),
                           "codes_match_reference": tgt.get("record", {}).get("codes_sha256") == REF_HASH,
                           "frames_host_marks": len(tgt.get("frames_host", []))},
                "timing": {"capture_requested_wall": req_wall, "arm_wall": arm_wall,
                           "arm_minus_request_ms": (None if not (arm_wall and req_wall)
                                                    else round((arm_wall - req_wall) * 1e3, 1)),
                           "generation_start_wall": tl.get("generation_start"),
                           "generation_end_wall": tl.get("generation_end"),
                           "arm_minus_gen_start_s": (None if not (arm_wall and tl.get("generation_start"))
                                                     else round(arm_wall - tl["generation_start"], 3)),
                           "arm_minus_gen_end_s": (None if not (arm_wall and tl.get("generation_end"))
                                                    else round(arm_wall - tl["generation_end"], 3))}}
        # ROI in frame index: frames whose host span brackets the arm instant
        fh = tgt.get("frames_host") or []
        if fh and arm_wall and tl.get("generation_start"):
            t0 = fh[0]["t_rel_ms"] / 1e3
            arm_rel = arm_wall - tl["generation_start"] + t0
            idx = None
            for i, f in enumerate(fh):
                if f["t_rel_ms"] / 1e3 >= arm_rel:
                    idx = i
                    break
            prof["roi"] = {"arm_relative_to_target_start_s": round(arm_rel, 3),
                           "first_frame_at_or_after_arm": idx,
                           "frame_marks_total": len(fh),
                           "note": ("frame index from the host per-frame marks of the SAME run; "
                                    "the capture window covers the dispatches that follow the arm, "
                                    "so the ROI starts at this frame and lasts for "
                                    "window_dispatches_requested dispatches")}
        index["profiles"].append(prof)
    json.dump(index, open(os.path.join(CAP, "F4_PROFILE_INDEX.json"), "w", encoding="utf-8"),
              indent=1, default=str)
    print(json.dumps({"profiles": len(index["profiles"]), "attempts": len(index["attempts"]),
                      "captured": [p["attempt"] for p in index["profiles"]]}, indent=1))
    for p in index["profiles"]:
        print(p["attempt"], p["bytes"], p["sha256"][:16], "codes_match=", p["target"]["codes_match_reference"],
              "roi=", p.get("roi"))


if __name__ == "__main__":
    sys.exit(main())
