#!/usr/bin/env python
"""build_animation_data.py — PUB10 layered animation data for the technical video.

Assembles animation/animation_data.json + animation/implementation_animation_data.json
from the extracted data files. Every measured field carries the provenance envelope:
value / unit / evidence_id / platform / source_commit / source_file / workload /
measurement_scope / evidence_class.
"""
from __future__ import annotations

import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.dirname(HERE)
DATA = os.path.join(PUB, "data")
EXT = os.path.join(PUB, "profiling", "extracted")

SRC = "a735a3b (remote main, PR #6 merged)"
PLATFORM = "RX 7900 XTX (gfx1100), Windows 11, torch 2.12.0+rocm7.14.1, HIP 7.14.60850"
WORKLOAD = "preregistered formal matrix: 5 cold processes x 3 seeds x 4 scenarios, warm pairs"


def m(value, unit, evidence_id, source_file, scope, eclass):
    return {"value": value, "unit": unit, "evidence_id": evidence_id, "platform": PLATFORM,
            "source_commit": SRC, "source_file": source_file, "workload": WORKLOAD,
            "measurement_scope": scope, "evidence_class": eclass}


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def rows(p):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> int:
    perf = load(os.path.join(DATA, "formal_performance.json"))
    abl = rows(os.path.join(DATA, "ablation_summary.csv"))
    ops = load(os.path.join(DATA, "operator_shapes.json"))["ops"]
    bit = load(os.path.join(DATA, "bit_exact_formal_matrix.json"))
    longf = load(os.path.join(DATA, "long_form_results.json"))
    be = load(os.path.join(DATA, "capture_break_even.json"))
    mem = rows(os.path.join(DATA, "memory_capacity.csv"))
    gc = rows(os.path.join(DATA, "graph_cost_summary.csv"))
    tax = load(os.path.join(EXT, "trace_taxonomies.json"))["traces"]
    brk = load(os.path.join(PUB, "profiling", "profile_frame_breakdown.json"))
    diff = load(os.path.join(DATA, "pcm_difference.json"))
    struct = load(os.path.join(DATA, "model_structure.json"))
    frame = load(os.path.join(DATA, "codec_frame_execution.json"))
    pred15 = load(os.path.join(DATA, "predictor_15_steps.json"))

    F11S = "research/QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json"
    R3KC = "research/QTT-GRAPH-1.0/evidence/r3/kernel_cost.json"
    R3GC = "research/QTT-GRAPH-1.0/evidence/r3/graph_cost.json"

    anim = {
        "schema": "qtt-pub/animation-data/1.0",
        "purpose": "layered data for the technical explainer video (Talker/Predictor/CPU/GPU/"
                   "kernel queue/capture/replay/caches/masks/tokens/PCM modules)",
        "source_commit": SRC,
        "actual_model_structure": struct,
        "codec_frame_execution": frame,
        "predictor_15_steps": pred15,
        "official_execution": {
            "aten_operator_events_per_frame": m(tax["official"]["aten_ops_per_frame_median"],
                                                "events/frame", "PUB04-TRACE-OFF",
                                                "profiling/extracted/trace_taxonomies.json",
                                                "stable decode window frames 30-39, complete windows "
                                                "only, profiled run (counts valid)",
                                                "MEASURED_TRACE"),
            "host_to_device_flow_events_per_frame": m(tax["official"]["flow_events_per_frame_median"],
                                                      "events/frame", "PUB04-TRACE-OFF",
                                                      "profiling/extracted/trace_taxonomies.json",
                                                      "same window; kineto flow-start records, NOT "
                                                      "HIP kernel launch API calls",
                                                      "MEASURED_TRACE"),
            "estimated_kernels_per_frame_note": "7,700 kernels/frame is the historical R3 op-instance "
                                                "ESTIMATE; no GPU kernel timeline exists on this "
                                                "stack and CPU traces cannot verify the kernel count",
            "estimated_kernels_per_frame": m(7700, "kernels/frame (estimate)", "R3-KC",
                                             R3KC, "op-instance structure estimate, not directly measured "
                                             "on this stack (GPU kernel timeline unavailable)", "DERIVED_FROM_MEASUREMENTS"),
            "ms_per_frame": m(brk["phases"][0]["stable_frame_ms_median"], "ms/frame", "PUB04-PHASES",
                              "profiling/profile_frame_breakdown.json", "uninstrumented phases run, "
                              "session 2026-12-14", "DERIVED_FROM_MEASUREMENTS"),
        },
        "static_cache_layout": {
            "buckets": [256, 512, 1024, 2048, 4096, 8192],
            "source": "research/QTT-GRAPH-1.0/qtt/core.py BUCKETS (52)",
            "valid_region_note": "attention sees only [0, l0+frames); the rest of the bucket is masked",
            "pool_memory": [{"cache_capacity": r["cache_capacity"], "pool_mb": m(float(r["pool_mb"]), "MB",
                             "R3-GC", R3GC, "fused runner graph pool", "MEASURED_TRACE")}
                             for r in mem if r["graph_variant"] == "fused"],
            "evidence_class": "MECHANISM_SCHEMATIC (layout) + MEASURED_TRACE (pool sizes)",
        },
        "device_mask": {
            "formula": "mask = where(kp <= pos, 0, finfo.min).view(1,1,1,cap)",
            "values": "0.0 allowed / finfo(dtype).min masked (identical values to official eager_mask)",
            "source": "research/QTT-GRAPH-1.0/qtt/core.py:353",
            "evidence_class": "MECHANISM_SCHEMATIC",
        },
        "graph_capture": {
            "cap512_fused_capture_ms_microbench": m(next(float(r["capture_ms"]) for r in gc
                                                         if r["graph"] == "cap512" and r["variant"] == "fused"),
                                                    "ms", "R3-GC", R3GC, "one-time capture, microbench",
                                                    "MEASURED_TRACE"),
            "formal_capture_range_ms": m(be["formal_capture_range_ms"], "ms/process", "QTS05-CCC",
                                         F11S, "cold_capture_costs, 5 formal processes (warmup, excluded "
                                         "from warm stats)", "MEASURED_TRACE"),
            "this_session_cap1024_capture_ms": m(brk["capture"]["capture_ms_stats"]["talker_step_cap1024_official"],
                                                 "ms", "PUB04-CAPTURE", "profiling/profile_frame_breakdown.json",
                                                 "capture inside the profiled run; memory-loaded session, "
                                                 "not comparable to single-runtime microbench", "MEASURED_TRACE"),
            "break_even_frames": m(be["break_even_frames_microbench"], "frames", "PUB09-BE",
                                   "data/capture_break_even.json", "formula: capture cost / per-frame "
                                   "saving (both measured)", "THEORETICAL_PROJECTION"),
            "evidence_class": "MEASURED_TRACE + THEORETICAL_PROJECTION (break-even)",
        },
        "graph_replay": {
            "replays_per_frame": m(1, "replay/frame", "PUB04-TRACE-F4",
                                   "profiling/extracted/trace_taxonomies.json",
                                   "F4 full-graph trace, 10 stable frames", "MEASURED_TRACE"),
            "cpu_launch_ms_fused_cap512": m(next(float(r["cpu_launch_ms"]) for r in gc
                                                 if r["graph"] == "cap512" and r["variant"] == "fused"),
                                            "ms", "R3-GC", R3GC, "single replay CPU API duration",
                                            "MEASURED_TRACE"),
            "replay_wall_ms_fused_cap512": m(next(float(r["replay_wall_ms"]) for r in gc
                                                  if r["graph"] == "cap512" and r["variant"] == "fused"),
                                             "ms", "R3-GC", R3GC, "replay wall time (includes GPU exec)",
                                             "MEASURED_TRACE"),
            "note": "CPU API duration is not GPU execution time; GPU kernel count unchanged by graphs",
        },
        "actual_profile_events": {
            tax_b: {k: v for k, v in t.items() if k not in ("definitions", "replay_durations_us")}
            for tax_b, t in tax.items()
        },
        "actual_graph_replay": {
            "per_frame": 1, "whole_generation_vd_short": 217,
            "evidence": "trace X-with-duration records (10 in window) + runtime counter 217/generation",
            "evidence_class": "MEASURED_TRACE"},
        "operator_microbenchmarks": [
            {"op": o["op"], "eager": m(o["eager_us"], "us", "R3-KC", R3KC, "same op/shape/dtype, eager",
                                       "MEASURED_TRACE"),
             "graph": m(o["graph_us"], "us", "R3-KC", R3KC, "same op inside a graph", "MEASURED_TRACE"),
             "per_frame": o.get("per_frame")} for o in ops],
        "ablation_results": abl,
        "formal_performance": perf,
        "bit_exact_comparison": {
            "pairs_total": m(bit["pairs_total"], "pairs", "QTS05", F11S, "formal matrix", "MEASURED_TRACE"),
            "pairs_bit_exact": m(bit["pairs_bit_exact"], "pairs", "QTS05", F11S, "codes+PCM+frames+sr",
                                 "MEASURED_TRACE"),
            "representative_pair": {"pcm_nonzero_diff": m(diff["nonzero_difference_samples"], "samples",
                                                          "PUB08", "data/pcm_difference.json",
                                                          "vd_short seed101 pair, byte-level", "MEASURED_TRACE"),
                                    "verdict": diff["verdict"]},
            "claim_boundary": "verified on tested samples; not a mathematical proof for all inputs",
        },
        "cold_warm_results": {
            "warm_pairs": 55, "cold_base_tech_pairs": 5,
            "capture_in_warmup": True,
            "cold_records_included_in_bit_exact": True,
            "source": F11S,
            "evidence_class": "DERIVED_FROM_MEASUREMENTS",
        },
        "long_form_results": {
            "f2_long": longf["f2_long"], "capacity_boundary_summary": {
                k: v for k, v in longf["capacity_boundary"].items() if k != "raw_boundary"},
            "evidence_class": "MEASURED_TRACE",
        },
    }
    os.makedirs(os.path.join(PUB, "animation"), exist_ok=True)
    with open(os.path.join(PUB, "animation", "animation_data.json"), "w", encoding="utf-8") as f:
        json.dump(anim, f, indent=1, ensure_ascii=False)
    print("written animation/animation_data.json")

    impl = {
        "schema": "qtt-pub/implementation-animation/1.0",
        "purpose": "step-by-step implementation animation (DynamicCache->StaticCache, mask, "
                   "predictor graph capture, fused full graph)",
        "source_commit": SRC,
        "scenes": [
            {"id": "dynamic_vs_static", "figure": "fig11",
             "source": "research/QTT-GRAPH-1.0/qtt/core.py:308-313",
             "data": {"dynamic": "grows per step", "static": {"buckets": [256, 512, 1024, 2048, 4096, 8192],
                      "in_place": True}}},
            {"id": "device_mask", "figure": "fig12",
             "source": "research/QTT-GRAPH-1.0/qtt/core.py:353",
             "data": {"allowed_value": 0.0, "masked_value": "finfo(dtype).min",
                      "generation": "device-side comparison kp<=pos, no H2D"}},
            {"id": "predictor_capture", "figure": "fig13",
             "source": "research/QTT-GRAPH-1.0/qtt/core.py:216-245,108-132",
             "data": {"steps": 15, "warmup_iters": 2, "side_stream": True, "fork_rng": True,
                      "static_buffers": ["in_buf [1,2,2048]", "out_buf [15]"]}},
            {"id": "full_graph_replay", "figure": "fig14",
             "source": "research/QTT-GRAPH-1.0/qtt/core.py:731-758",
             "data": {"per_frame_outside_graph": ["outer sampling _draw", "EOS stopping check",
                                                  "ctrl writes", "bucket growth (rare)"],
                      "per_frame_inside_graph": ["talker step", "predictor 15 steps"],
                      "measured": {"official_aten_operator_events_per_frame":
                                   tax["official"]["aten_ops_per_frame_median"],
                                   "f4_aten_operator_events_per_frame":
                                   tax["full_graph"]["aten_ops_per_frame_median"],
                                   "official_host_to_device_flow_events_per_frame":
                                   tax["official"]["flow_events_per_frame_median"],
                                   "f4_replays_per_frame": 1,
                                   "note": "flow events are kineto flow-start links, not HIP "
                                           "kernel launch API calls"}}},
            {"id": "codec_frame", "figure": "fig04",
             "source": "data/codec_frame_execution.json",
             "data": {"forwards_per_frame": 16, "predictor_steps": 15, "talker_steps": 1,
                      "frames_per_s": 12.5, "samples_per_frame": 1920, "sr": 24000}},
        ],
    }
    with open(os.path.join(PUB, "animation", "implementation_animation_data.json"), "w", encoding="utf-8") as f:
        json.dump(impl, f, indent=1, ensure_ascii=False)
    print("written animation/implementation_animation_data.json")
    return 0


if __name__ == "__main__":
    main()
