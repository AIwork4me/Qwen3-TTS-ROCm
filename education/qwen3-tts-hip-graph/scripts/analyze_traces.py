#!/usr/bin/env python
"""analyze_traces.py — PUB04 trace extraction (v2, matches the actual kineto output).

Trace facts established by inspection (profiler_environment.json + raw traces):
  * aten op events: name startswith "aten::", cat key MISSING, one 'X' record each.
  * GPU-launch records: cat == "cpu_to_cuda", ph == "s" — one per aten op that launches
    GPU work (host->device flow link). No separate runtime-API events exist on this build.
  * user annotations: qtt_frame_<n> (frame starts) and qtt_graph_replay (replays),
    cat key MISSING.
  * Per-frame attribution uses [marker_i.ts, marker_{i+1}.ts) — NOT the marker's own dur.
  * Profiler wall-clock overhead is large (window spanned ~7.3 s for 10 frames on the
    official backend, ~6x); event COUNTS are unaffected by timing distortion, durations
    in this trace are NOT comparable to uninstrumented runs.
"""
from __future__ import annotations

import csv
import gzip
import json
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.dirname(HERE)
RAW = os.path.join(PUB, "profiling", "raw")
EXT = os.path.join(PUB, "profiling", "extracted")


def read_trace(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt", encoding="utf-8") as f:
        tr = json.load(f)
    if isinstance(tr, dict):
        return tr.get("traceEvents") or []
    return tr if isinstance(tr, list) else []


def main() -> int:
    os.makedirs(EXT, exist_ok=True)
    backends = sys.argv[1:] or ["official", "static_eager", "pred_graph", "full_graph"]
    summary_rows, per_frame_rows, tax = [], [], {}
    for b in backends:
        p = os.path.join(RAW, f"{b}_trace.json.gz")
        if not os.path.exists(p):
            print("missing", p, "- skipped")
            continue
        ev = read_trace(p)
        n_events = len(ev)
        n_aten = sum(1 for e in ev if isinstance(e, dict)
                     and str(e.get("name", "")).startswith("aten::")
                     and e.get("cat") != "cpu_to_cuda")
        n_flow = sum(1 for e in ev if isinstance(e, dict) and e.get("cat") == "cpu_to_cuda")
        n_replays = sum(1 for e in ev if isinstance(e, dict)
                        and str(e.get("name", "")) == "qtt_graph_replay")

        # frame markers -> per-frame ts windows
        markers = {}
        for e in ev:
            if isinstance(e, dict):
                m = re.fullmatch(r"qtt_frame_(\d+)", str(e.get("name", "")))
                if m:
                    markers[int(m.group(1))] = e["ts"]
        fidx = sorted(markers)
        per_frame = []
        for i, fi in enumerate(fidx):
            t0 = markers[fi]
            t1 = markers[fidx[i + 1]] if i + 1 < len(fidx) else (t0 + (markers[fi] - markers[fidx[i - 1]] if i else 0))
            if t1 <= t0:
                continue
            evs = [e for e in ev if isinstance(e, dict) and e.get("ts") is not None
                   and t0 <= e["ts"] < t1]
            per_frame.append({
                "backend": b, "frame": fi,
                "aten_ops": sum(1 for e in evs if str(e.get("name", "")).startswith("aten::")
                                and e.get("cat") != "cpu_to_cuda"),
                "gpu_launch_records": sum(1 for e in evs if e.get("cat") == "cpu_to_cuda"),
                "replays": sum(1 for e in evs if str(e.get("name", "")) == "qtt_graph_replay"),
            })
            per_frame_rows.append(per_frame[-1])
        # capture trace: measure capture->first-replay phase from replay markers
        tax[b] = {
            "window_frames": [fidx[0], fidx[-1]] if fidx else None,
            "n_frames_annotated": len(fidx),
            "events_total": n_events,
            "aten_op_events": n_aten,
            "aten_ops_per_frame_median": statistics.median([r["aten_ops"] for r in per_frame]) if per_frame else None,
            "gpu_launch_flow_events": n_flow,
            "gpu_launch_records_per_frame_median": statistics.median([r["gpu_launch_records"] for r in per_frame]) if per_frame else None,
            "graph_replay_events": n_replays,
            "replays_per_frame_median": statistics.median([r["replays"] for r in per_frame]) if per_frame else None,
            "definitions": {
                "aten_op_events": "host-side aten op calls recorded by the profiler (one X record "
                                  "each; includes host-only ops)",
                "gpu_launch_flow_events": "per-op host->GPU launch linkage records (cat "
                                          "cpu_to_cuda, ph 's'); the closest thing to a host "
                                          "launch count this build exports; NOT a GPU kernel "
                                          "timeline (GPU kernel count remains an estimate)",
                "profiler_overhead": "event counts valid; wall durations inflated (official "
                                     "window 7.3 s vs ~1.2 s uninstrumented)",
            },
        }
        print(b, json.dumps({k: v for k, v in tax[b].items()
                             if not isinstance(v, dict) and k != "definitions"}), flush=True)
    with open(os.path.join(EXT, "profile_event_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "window_frames", "n_frames_annotated", "events_total",
                                          "aten_op_events", "aten_ops_per_frame_median",
                                          "gpu_launch_flow_events", "gpu_launch_records_per_frame_median",
                                          "graph_replay_events", "replays_per_frame_median"])
        w.writeheader()
        for b, t in tax.items():
            w.writerow({"backend": b, **{k: t[k] for k in
                         ("window_frames", "n_frames_annotated", "events_total", "aten_op_events",
                          "aten_ops_per_frame_median", "gpu_launch_flow_events",
                          "gpu_launch_records_per_frame_median", "graph_replay_events",
                          "replays_per_frame_median")}})
    with open(os.path.join(EXT, "per_frame_launches.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "frame", "aten_ops", "gpu_launch_records", "replays"])
        w.writeheader()
        for r in per_frame_rows:
            w.writerow(r)
    with open(os.path.join(EXT, "trace_taxonomies.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "qtt-pub/trace-taxonomy/1.1", "traces": tax}, f, indent=1, ensure_ascii=False)
    print("written profiling/extracted/{profile_event_summary.csv,per_frame_launches.csv,trace_taxonomies.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
