#!/usr/bin/env python
"""r3_attribution.py - QTT-GRAPH-1.2 / R3-06 GPU time breakdown, critical path, attribution.

Measurement model (per generated frame k of a real run, CUDA events on the model's own stream):

  gpu_span_ms[k]  elapsed(pre_k, post_k), where pre is recorded immediately before the frame's
                  GPU work is enqueued and post immediately after it is enqueued. Because the
                  host does not synchronise inside the bracket, this is the GPU-observed span of
                  the frame: kernel execution PLUS any time the GPU sat idle waiting for the
                  host to enqueue the rest of the frame.
  gap_ms[k]       elapsed(post_k, pre_{k+1}): the GPU had nothing queued (host-side sampling,
                  token bookkeeping, D2H sync, allocator work).
  host_ms[k]      perf_counter interval of the same boundaries (submission cadence).
  wall            the formal, uninstrumented generation time of the same backend.

The kernel-only lower bound comes from an independent measurement: the duration of ONE F4 graph
replay, measured with a pair of events around g.replay() (kernel_sequence/graph_nodes_f4.json).
Because one replay is the whole frame (8,205 kernel + 103 memcpy nodes) and every backend runs the
same kernels (bit-identical output, same modules), that replay duration is the per-frame kernel
execution time for every mode.

Attribution identity used (exclusive, no double counting):
    wall(B1) - wall(F4) = [span(B1) - span(F4)] + [gap(B1) - gap(F4)] + residual
    span(X) - kernel = intra-frame submission stall of X
"""
from __future__ import annotations
import csv
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
TL = os.path.join(ROOT, "benchmarks", "timeline")
BK = os.path.join(ROOT, "benchmarks", "raw")
KS = os.path.join(ROOT, "kernel_sequence")
OUT = os.path.join(ROOT, "attribution")
ORDER = ["B1", "F1", "F2", "F4"]


def med(x):
    return round(st.median(x), 4) if x else None


def load_timeline(label):
    """prefer the t2 run (pre/post-event protocol); fall back to t1"""
    for tag in ("t2", "t1"):
        p = os.path.join(TL, f"timeline_{ {'B1':'official','F1':'static_eager','F2':'pred_graph','F4':'full_graph'}[label] }_{tag}.json")
        if os.path.exists(p):
            return json.load(open(p, encoding="utf-8"))
    return None


def main():
    os.makedirs(OUT, exist_ok=True)
    base = os.path.join(TL, "timeline_")
    tl = {}
    for p in sorted(glob.glob(os.path.join(TL, "timeline_*_t2.json"))):
        d = json.load(open(p, encoding="utf-8"))
        tl[d["label"]] = d
    if not tl:
        print("no timeline data"); return 1
    nodes = json.load(open(os.path.join(KS, "graph_nodes_f4.json"), encoding="utf-8")) \
        if os.path.exists(os.path.join(KS, "graph_nodes_f4.json")) else None
    kernel_ms = (nodes["replay_ms"]["median"] if nodes else None)
    bench = {}
    for p in sorted(glob.glob(os.path.join(BK, "bench_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        bench.setdefault(d["label"], []).extend(r["wall_s"] for r in d["records"])

    crit = {"schema": "qtt-graph-1.2/critical-path/1.0",
            "kernel_time_lower_bound_ms": kernel_ms,
            "kernel_time_source": "median duration of one F4 graph replay (event pair around CUDAGraph.replay)",
            "graph_nodes_per_replay": (nodes["graph"] if nodes else None),
            "per_mode": {}, "attribution": {}}
    rows = []
    for lab in ORDER:
        if lab not in tl:
            continue
        run = tl[lab]["runs"][0]
        n = len(run["gpu_span_ms"])
        skip = 8 if lab in ("F2", "F4") else 4          # graph construction frames
        gpu = [x for x in run["gpu_span_ms"][skip:] if x > 0]
        gap = [x for x in run.get("gap_ms", [])[max(0, skip - 1):] if x >= 0]
        host = run["host_ms"][skip:]
        wall = med(bench.get(lab, [run["wall_s"]]))
        span = med(gpu)
        g = med(gap)
        stall = round(span - kernel_ms, 3) if (kernel_ms and span) else None
        rec = {"label": lab, "backend": tl[lab]["backend"], "frames": run["frames"],
               "wall_median_s": wall, "steady_frames": len(gpu),
               "gpu_span_median_ms": span, "gpu_span_p95_ms": round(sorted(gpu)[int(.95 * len(gpu))], 3),
               "host_interval_median_ms": med(host),
               "inter_frame_gap_median_ms": g,
               "inter_frame_gap_p95_ms": round(sorted(gap)[int(.95 * len(gap))], 3) if gap else None,
               "intra_frame_stall_ms": stall,
               "kernel_time_ms": kernel_ms,
               "gpu_busy_ratio_span_over_wall": round(span / (wall * 1e3 / run["frames"]), 4) if wall else None,
               "kernel_share_of_span": round(kernel_ms / span, 4) if (kernel_ms and span) else None,
               "sum_span_s": round(sum(gpu) / 1e3, 3), "sum_gap_s": round(sum(gap) / 1e3, 3),
               "trace_tag": tl[lab]["tag"]}
        rows.append(rec); crit["per_mode"][lab] = rec
    with open(os.path.join(OUT, "GPU_TIME_BREAKDOWN.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)

    att = []
    b = crit["per_mode"].get("B1")
    if b:
        for lab in ORDER[1:]:
            m = crit["per_mode"].get(lab)
            if not m:
                continue
            d_wall = round(b["wall_median_s"] - m["wall_median_s"], 3)
            d_span = round(b["gpu_span_median_ms"] - m["gpu_span_median_ms"], 3)
            d_gap = round(b["inter_frame_gap_median_ms"] - m["inter_frame_gap_median_ms"], 3)
            frames = b["frames"]
            saved_span_s = round(d_span * frames / 1e3, 3)
            saved_gap_s = round(d_gap * frames / 1e3, 3)
            explained = round(saved_span_s + saved_gap_s, 3)
            att.append({"from": "B1", "to": lab, "wall_saved_s": d_wall,
                        "speedup": round(b["wall_median_s"] / m["wall_median_s"], 4),
                        "saved_gpu_span_s": saved_span_s,
                        "saved_inter_frame_gap_s": saved_gap_s,
                        "saved_intra_frame_stall_s": round(
                            (b["intra_frame_stall_ms"] - (m["intra_frame_stall_ms"] or 0)) * frames / 1e3, 3),
                        "kernel_time_saved_s": 0.0,
                        "explained_s": explained,
                        "unexplained_s": round(d_wall - explained, 3),
                        "unexplained_frac": round((d_wall - explained) / d_wall, 4) if d_wall else None,
                        "evidence": "CUDA-event per-frame span + inter-frame gaps (same run); formal wall",
                        "confidence": "A/B (measured on the hardware timeline; single-variable backend change)"})
            crit["attribution"][f"B1->{lab}"] = att[-1]
    if att:
        with open(os.path.join(OUT, "ACCELERATION_ATTRIBUTION.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(att[0].keys()))
            w.writeheader(); w.writerows(att)
    json.dump(crit, open(os.path.join(OUT, "CRITICAL_PATH.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps({"kernel_time_ms": kernel_ms,
                      "nodes": (nodes["graph"]["nodes"] if nodes else None)}, indent=1))
    for r in rows:
        print({k: r[k] for k in ("label", "wall_median_s", "gpu_span_median_ms",
                                 "inter_frame_gap_median_ms", "intra_frame_stall_ms",
                                 "kernel_share_of_span")})
    print()
    for a in att:
        print(a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
