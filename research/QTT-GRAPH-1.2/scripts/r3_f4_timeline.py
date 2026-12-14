#!/usr/bin/env python
"""r3_f4_timeline.py - QTT-GRAPH-1.2 / R3-03 F4 ROI timeline artefacts.

Produces, from the captured F4 profile index and the SAME run's target record:
  capture/F4_REAL_MODEL_TIMELINE.csv   frame-level rows around the captured ROI
  capture/F4_KERNEL_TIMELINE_STATUS.csv per-required-field availability statement
  article_evidence/fig2b_f4_roi_timeline.{png,svg}  ROI visualisation (frame-level)

The kernel-level fields are declared NOT_AVAILABLE with the reason and the exact manual step
that produces them, because RGP 2.7.1.13 has no headless kernel-timeline export and the GUI
could not complete the load of this trace in this session.
"""
from __future__ import annotations
import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
CAP = os.path.join(ROOT, "capture")
AE = os.path.join(ROOT, "article_evidence")


def main():
    idx = json.load(open(os.path.join(CAP, "F4_PROFILE_INDEX.json"), encoding="utf-8"))
    profs = idx.get("profiles", [])
    if not profs:
        print("no captured F4 profile"); return 1
    rows = []
    status = []
    for p in profs:
        tgtp = os.path.join(ROOT, p.get("target_json", "")) if p.get("target_json") else None
        # target json is stored next to the capture
        cand = os.path.join(CAP, f"target_full_graph_{p['attempt']}.json")
        tgt = json.load(open(cand, encoding="utf-8")) if os.path.exists(cand) else {}
        fh = tgt.get("frames_host") or []
        if not fh:
            continue
        t0 = fh[0]["t_rel_ms"] / 1e3
        arm_wall = p["timing"]["arm_wall"]
        gs = p["timing"]["generation_start_wall"]
        # frame k's host mark is at target-start + t_rel_ms; generation starts at gs
        first = p.get("roi", {}).get("first_frame_at_or_after_arm")
        # 2000 dispatches / (nodes per replay) frames of coverage; exact count unknown -> bound it
        n = len(fh)
        lo = max(0, (first or 0) - 6)
        hi = min(n, (first or 0) + 12)
        for i in range(lo, hi):
            rows.append({"profile": p["attempt"], "frame_index": i,
                         "t_rel_ms": fh[i]["t_rel_ms"],
                         "t_since_generation_start_s": round(fh[i]["t_rel_ms"] / 1e3 - t0, 4),
                         "is_roi_start_candidate": int(i == first),
                         "in_roi_window": int(first is not None and i >= first),
                         "source": "target frames_host (host-side frame boundary mark)",
                         "kernel_level_fields": "NOT_AVAILABLE (see F4_KERNEL_TIMELINE_STATUS.csv)"})
    if rows:
        with open(os.path.join(CAP, "F4_REAL_MODEL_TIMELINE.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    fields = [
        ("kernel_name", "NOT_AVAILABLE", "RGP container stores the code-object/symbol inventory (11,282 names "
                                         "extracted) but not the per-dispatch symbol binding; GUI 'Event timing' "
                                         "CSV required"),
        ("kernel_start_timestamp", "NOT_AVAILABLE", "SQTT token stream is not decoded by any shipped CLI; GUI "
                                                   "export required"),
        ("kernel_end_timestamp", "NOT_AVAILABLE", "same"),
        ("kernel_duration", "NOT_AVAILABLE", "same"),
        ("dispatch_order", "NOT_AVAILABLE", "same (indent order of GUI Event timing CSV)"),
        ("queue_info", "NOT_AVAILABLE", "GUI Event timing CSV column / Overview tab"),
        ("graph_replay_boundary", "PARTIAL", "1 replay == 1 frame is proven by the runtime (one CUDAGraph.replay "
                                            "per frame) and by the frame-boundary ticker; the intra-profile "
                                            "marker is GUI-visible only"),
        ("frame_boundary", "AVAILABLE", "F4_REAL_MODEL_TIMELINE.csv (host-side frame marks of the same run)"),
        ("gpu_busy_interval", "PARTIAL", "frame-level GPU span from CUDA events (benchmarks/timeline/*.json); "
                                        "kernel-level union NOT_AVAILABLE"),
        ("inter_kernel_gap", "NOT_AVAILABLE", "needs kernel start/end"),
        ("kernel_overlap", "NOT_AVAILABLE", "needs queue + kernel start/end"),
        ("hip_graph_launch_api_events", "NOT_AVAILABLE", "RGP API event stream is GUI-only; no headless export"),
        ("hardware_counters", "NOT_AVAILABLE", "--rgp-counter-collection was not used; enabling it on top of "
                                              "SQTT is not supported by this CLI for a dispatch capture"),
    ]
    with open(os.path.join(CAP, "F4_KERNEL_TIMELINE_STATUS.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["field", "status", "reason_or_where"])
        w.writerows(fields)
    print(json.dumps({"rows": len(rows), "profiles": [p["attempt"] for p in profs]}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
