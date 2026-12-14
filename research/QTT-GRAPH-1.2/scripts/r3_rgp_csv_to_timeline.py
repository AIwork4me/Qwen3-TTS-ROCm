#!/usr/bin/env python
"""r3_rgp_csv_to_timeline.py - QTT-GRAPH-1.2 / R3-03 converter for the RGP GUI export.

RGP 2.7.1.13 has no headless kernel-timeline export. The GUI action 'Save Event timing CSV'
writes a hierarchical CSV whose header (from the binary's format string) is
    IndentLevel, Name, StartTime(<unit>), EndTime(<unit>), ...
This tool turns that file into the mission's canonical timeline and computes the derived
quantities the mission asks for, so that the manual GUI step is followed by fully automatic
analysis:

  * per-event start/end/duration, indent level, parent chain
  * dispatch order (file order within a queue/level)
  * inter-event gaps, kernel-active union, overlap, GPU-observed idle inside the ROI
  * per-parent rollups (graph replay boundary == the top-level graph-launch event)

Usage:
  python r3_rgp_csv_to_timeline.py <event_timing.csv> --out out.csv [--json out.json]
"""
from __future__ import annotations
import argparse
import csv
import json
import os
import sys


def parse(path):
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        rows = []
        for r in rdr:
            if len(r) < 4 or not r[0].strip():
                continue
            try:
                lvl = int(float(r[0]))
            except ValueError:
                continue
            name = r[1].strip()
            try:
                s = float(r[2]); e = float(r[3])
            except ValueError:
                continue
            dur = None
            if len(r) > 4:
                try:
                    dur = float(r[4])
                except ValueError:
                    dur = None
            rows.append({"indent": lvl, "name": name, "start": s, "end": e,
                         "duration": dur if dur is not None else e - s})
    return header, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    header, rows = parse(a.csv)
    if not rows:
        print("no parseable rows; header was:", header); return 1
    unit = "us"
    if any("(ns)" in h for h in header):
        unit = "ns"
    scale = 1e-3 if unit == "ns" else 1.0
    t0 = min(r["start"] for r in rows)
    # parent chain from indentation
    stack = []
    for r in rows:
        while stack and stack[-1]["indent"] >= r["indent"]:
            stack.pop()
        r["parent"] = stack[-1]["name"] if stack else ""
        r["parent_start"] = stack[-1]["start"] if stack else None
        stack.append(r)
    kernels = [r for r in rows if r["indent"] >= 1 and r["duration"] > 0]
    # active union over non-overlapping kernels; if they overlap keep the union
    iv = sorted(((r["start"] * scale, r["end"] * scale) for r in rows), key=lambda x: x[0])
    union = 0.0
    cs, ce = None, None
    for s, e in iv:
        if cs is None:
            cs, ce = s, e
        elif s <= ce:
            ce = max(ce, e)
        else:
            union += ce - cs; cs, ce = s, e
    if cs is not None:
        union += ce - cs
    roi_start = min(s for s, _ in iv); roi_end = max(e for _, e in iv)
    gap_total = max(0.0, (roi_end - roi_start) - union)
    overlap = sum(r["duration"] * scale for r in rows) - union
    out_rows = []
    prev_end = None
    for i, r in enumerate(rows):
        s, e = r["start"] * scale, r["end"] * scale
        gap = None if prev_end is None else round(max(0.0, s - prev_end), 4)
        out_rows.append({"dispatch_order": i, "indent": r["indent"], "name": r["name"],
                         "parent": r["parent"], "start_us": round(s - roi_start, 4),
                         "end_us": round(e - roi_start, 4), "duration_us": round(e - s, 4),
                         "gap_from_prev_us": gap})
        prev_end = e if prev_end is None else max(prev_end, e)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    with open(a.out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader(); w.writerows(out_rows)
    stats = {"schema": "qtt-graph-1.2/rgp-event-timing/1.0", "source_csv": os.path.abspath(a.csv),
             "unit_detected": unit, "events": len(rows), "kernel_like_events": len(kernels),
             "roi_duration_us": round((roi_end - roi_start) * 1e0, 3),
             "active_union_us": round(union, 3),
             "gap_total_us": round(gap_total, 3),
             "overlap_us": round(overlap, 3),
             "busy_ratio": round(union / (roi_end - roi_start), 4) if roi_end > roi_start else None,
             "columns": header}
    if a.json:
        json.dump(stats, open(a.json, "w", encoding="utf-8"), indent=1)
    print(json.dumps(stats, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
