#!/usr/bin/env python
"""analyze_traces.py — PUB04 trace extraction (v3, PRECISION TAXONOMY).

Event semantics established by direct inspection of the raw traces (P00 audit):

  * Exactly two record types exist in every trace:
      - (cat MISSING, ph 'X')  complete events: aten operator calls AND the
        record_function annotations (qtt_frame_<n>, qtt_graph_replay);
      - (cat 'cpu_to_cuda', ph 's')  flow-START records with a unique flow id.
  * There is NO HIP runtime API trace: no hipLaunchKernel/cuLaunchKernel events exist.
  * The cpu_to_cuda flow-start records are kineto host->device flow LINKS emitted for
    ~97% of the aten op records AND for the annotations. Their names include pure
    host-side metadata ops (aten::as_strided, aten::view, aten::empty_strided) that
    cannot launch GPU work. Therefore flow events are NOT "HIP kernel launch API
    calls" and must never be reported as such.
  * Replay annotations: each replay emits ONE 'X' complete event WITH a real duration
    (~3.3-3.8 ms CPU-side submission wall) plus ONE 's' flow record at the same ts.
    actual replay count = number of 'X' records with dur != null, cross-checked
    against the runtime counter (replays == decoded frames per generation).

Per-frame windows use [marker_i.ts, marker_{i+1}.ts). The window after the LAST
marker has no next marker; it is EXCLUDED from per-frame medians (a sensitivity
check with an extrapolated end is reported alongside).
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

FLOW_CAT = "cpu_to_cuda"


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
    tax = {}
    per_frame_rows = []
    for b in backends:
        p = os.path.join(RAW, f"{b}_trace.json.gz")
        if not os.path.exists(p):
            print("missing", p, "- skipped")
            continue
        ev = read_trace(p)
        n_events = len(ev)

        x_atten = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("aten::")]
        flows = [e for e in ev if e.get("cat") == FLOW_CAT]
        flows_ann_named = sum(1 for e in flows if str(e.get("name", "")).startswith("qtt_"))
        flow_ids = [e.get("id") for e in flows]
        ids_unique = len({str(i) for i in flow_ids}) == len(flow_ids)
        ann_frame = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")).startswith("qtt_frame_")]
        ann_replay_x = [e for e in ev if e.get("ph") == "X" and str(e.get("name", "")) == "qtt_graph_replay"
                        and e.get("dur") is not None]
        ann_replay_flow = [e for e in ev if e.get("ph") == "s" and str(e.get("name", "")) == "qtt_graph_replay"]

        # frame markers -> fully-determined per-frame windows
        markers = {}
        for e in ann_frame:
            m = re.fullmatch(r"qtt_frame_(\d+)", str(e.get("name", "")))
            markers[int(m.group(1))] = e["ts"]
        fidx = sorted(markers)
        per_frame = []
        excluded_last = False
        for i, fi in enumerate(fidx):
            if i + 1 >= len(fidx):
                excluded_last = True          # no next marker: window end not determined
                continue
            t0, t1 = markers[fi], markers[fidx[i + 1]]
            evs = [e for e in ev if isinstance(e, dict) and e.get("ts") is not None and t0 <= e["ts"] < t1]
            per_frame.append({
                "backend": b, "frame": fi, "window_end_determined": True,
                "aten_operator_events": sum(1 for e in evs if e.get("ph") == "X"
                                            and str(e.get("name", "")).startswith("aten::")),
                "host_to_device_flow_events": sum(1 for e in evs if e.get("cat") == FLOW_CAT),
                "actual_graph_replays": sum(1 for e in evs if e.get("ph") == "X"
                                            and str(e.get("name", "")) == "qtt_graph_replay"
                                            and e.get("dur") is not None),
            })
        # sensitivity: include the last frame with an extrapolated end
        if excluded_last and len(fidx) >= 2:
            step = markers[fidx[-1]] - markers[fidx[-2]]
            t0, t1 = markers[fidx[-1]], markers[fidx[-1]] + step
            evs = [e for e in ev if isinstance(e, dict) and e.get("ts") is not None and t0 <= e["ts"] < t1]
            sens = {"frame": fidx[-1], "window_end_determined": False,
                    "aten_operator_events": sum(1 for e in evs if e.get("ph") == "X"
                                                and str(e.get("name", "")).startswith("aten::")),
                    "host_to_device_flow_events": sum(1 for e in evs if e.get("cat") == FLOW_CAT),
                    "actual_graph_replays": sum(1 for e in evs if e.get("ph") == "X"
                                                and str(e.get("name", "")) == "qtt_graph_replay"
                                                and e.get("dur") is not None)}
        else:
            sens = None
        for r in per_frame:
            per_frame_rows.append(r)

        # runtime counter cross-reference (whole generation, from the phase/trace JSON)
        brk = json.load(open(os.path.join(PUB, "profiling", "profile_frame_breakdown.json"),
                             encoding="utf-8"))
        rt_entry = next((t for t in brk["traces"] if t["backend"] == b), None)
        runtime_replays_generation = rt_entry["replays_observed"] if rt_entry else None
        replay_durs_us = [round(e["dur"], 1) for e in ann_replay_x]

        tax[b] = {
            "trace_events_total": n_events,
            "aten_operator_event_count": len(x_atten),
            "host_to_device_flow_event_count": len(flows),
            "flow_start_count": len(flows),                      # all flows are ph 's'
            "unique_flow_count": len({str(i) for i in flow_ids}),
            "flow_ids_all_unique": ids_unique,
            "flow_annotation_named": flows_ann_named,
            "graph_replay_annotation_count": len(ann_replay_x) + len(ann_replay_flow),
            "actual_graph_replay_count": len(ann_replay_x),
            "replay_durations_us": replay_durs_us,
            "runtime_replay_counter_whole_generation": runtime_replays_generation,
            "replay_counter_consistent": (runtime_replays_generation is not None
                                          and runtime_replays_generation >= len(ann_replay_x)),
            "aten_ops_per_frame_median": statistics.median([r["aten_operator_events"] for r in per_frame]) if per_frame else None,
            "flow_events_per_frame_median": statistics.median([r["host_to_device_flow_events"] for r in per_frame]) if per_frame else None,
            "replays_per_frame_median": statistics.median([r["actual_graph_replays"] for r in per_frame]) if per_frame else None,
            "frames_in_complete_windows": len(per_frame),
            "last_frame_window": sens,
            "definitions": {
                "aten_operator_event_count": "complete ('X') profiler records of aten op calls; "
                                             "host-side dispatch work actually executed per frame",
                "host_to_device_flow_event_count": "kineto flow-START records (cat cpu_to_cuda, "
                                                   "ph 's', unique flow id) linking profiler records "
                                                   "toward the device context; emitted for ~97% of "
                                                   "aten ops AND for annotations on this build; "
                                                   "their names include pure host metadata ops "
                                                   "(as_strided/view/empty_strided), so they are "
                                                   "NOT HIP kernel launch API calls",
                "actual_graph_replay_count": "'X' records named qtt_graph_replay that carry a real "
                                             "duration (each replay emits exactly one such record "
                                             "plus one flow record at the same ts)",
                "no_gpu_kernel_timeline": "confirmed: no HIP runtime API events and no GPU-side "
                                          "events exist in these traces (PROFILER_CAPABILITY_REPORT)",
                "last_frame_window": "excluded from medians; sensitivity row keeps the "
                                     "extrapolated-end variant",
            },
        }
        compact = {k: v for k, v in tax[b].items()
                   if k != "definitions" and not isinstance(v, list) and not isinstance(v, dict)}
        print(b, json.dumps(compact), flush=True)

    with open(os.path.join(EXT, "profile_event_summary.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "backend", "trace_events_total", "aten_operator_event_count",
            "host_to_device_flow_event_count", "flow_start_count", "unique_flow_count",
            "flow_ids_all_unique", "graph_replay_annotation_count", "actual_graph_replay_count",
            "runtime_replay_counter_whole_generation", "replay_counter_consistent",
            "aten_ops_per_frame_median", "flow_events_per_frame_median", "replays_per_frame_median",
            "frames_in_complete_windows"])
        w.writeheader()
        for b, t in tax.items():
            w.writerow({k: t.get(k) for k in w.fieldnames})
    with open(os.path.join(EXT, "per_frame_launches.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["backend", "frame", "window_end_determined",
                                          "aten_operator_events", "host_to_device_flow_events",
                                          "actual_graph_replays"])
        w.writeheader()
        for r in per_frame_rows:
            w.writerow(r)
    with open(os.path.join(EXT, "trace_taxonomies.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "qtt-pub/trace-taxonomy/2.0",
                   "supersedes": "1.1 (cpu_to_cuda mislabelled as launch API records; "
                                 "replay annotations mis-divided by 2)",
                   "no_hip_runtime_api_trace": True,
                   "legacy_values_v1": {"official": 29140, "static_eager": 28962,
                                        "pred_graph": 8421, "full_graph": 223,
                                        "note": "v1 counted ALL cpu_to_cuda records per frame "
                                                "(flow events incl. annotation-named ones) and "
                                                "labelled them host launch API calls; v1 replay "
                                                "median 2.0/frame counted begin+flow pairs; the "
                                                "v1 flow medians happened to be close to the v2 "
                                                "aten-op medians because flows pair ~97% of ops"},
                   "traces": tax}, f, indent=1, ensure_ascii=False)
    print("written profiling/extracted/{profile_event_summary.csv,per_frame_launches.csv,trace_taxonomies.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
