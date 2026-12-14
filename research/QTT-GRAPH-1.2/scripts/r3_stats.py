#!/usr/bin/env python
"""r3_stats.py - QTT-GRAPH-1.2 / R3-04 statistics over the raw benchmark records.

Reads benchmarks/raw/bench_<backend>_<tag>.json, writes
  benchmarks/B1_F1_F2_F4_RAW_BENCHMARK.csv   (one row per generation)
  benchmarks/B1_F1_F2_F4_STATISTICS.json     (median/mean/sd/p95/95%CI, speedups, per-process)
All timing values are the formal generation wall time (uninstrumented, identical boundary).
"""
from __future__ import annotations
import glob
import json
import os
import sys
from statistics import mean, median, pstdev

HERE = os.path.dirname(os.path.abspath(__file__))
BM = os.path.abspath(os.path.join(HERE, "..", "benchmarks"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}
ORDER = ["B1", "F1", "F2", "F4"]


def ci95(v):
    n = len(v)
    if n < 2:
        return [None, None]
    try:
        from scipy import stats
        m, s = mean(v), (pstdev(v) * n / (n - 1)) ** 0.5
        h = stats.t.ppf(0.975, n - 1) * s / (n ** 0.5)
        return [round(m - h, 4), round(m + h, 4)]
    except Exception:
        m = mean(v)
        s = (pstdev(v) * n / (n - 1)) ** 0.5
        return [round(m - 1.96 * s / n ** 0.5, 4), round(m + 1.96 * s / n ** 0.5, 4)]


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(BM, "raw", "bench_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for r in d["records"]:
            rows.append({
                "label": LABEL[d["backend"]], "backend": d["backend"], "process_tag": d["tag"],
                "pid": d["pid"], "rep": r["rep"], "gen_index": r.get("gen_index"),
                "wall_s": r["wall_s"], "frames": r["frames"], "audio_s": r["audio_s"],
                "rtf": r["rtf"], "realtime_speed": r["realtime_speed"],
                "ms_per_frame": r["ms_per_frame"], "frames_per_s": r["frames_per_s"],
                "codes_sha256": r["codes_sha256"], "pcm_sha256": r["pcm_sha256"],
                "eos_in_codes": r["eos_in_codes"],
                "codes_complete": r.get("complete"),
                "peak_alloc_mb": (r.get("peak_vram") or {}).get("allocated_mb"),
                "peak_reserved_mb": (r.get("peak_vram") or {}).get("reserved_mb"),
                "load_s": d.get("load_s"), "max_new_tokens_effective": r.get("max_new_tokens_effective"),
                "frame_marks_n": r.get("frame_marks_n"),
                "frame_host_median_ms": (r.get("frame_host_ms") or {}).get("median"),
                "frame_host_p95_ms": (r.get("frame_host_ms") or {}).get("p95"),
                "warmup_wall_s": (d.get("warmup") or {}).get("wall_s"),
                "runtime_replays": (r.get("runtime") or {}).get("replays"),
                "gpu_sampler_csv": d.get("gpu_sampler_csv"),
            })
    if not rows:
        print("no benchmark rows"); return 1
    os.makedirs(BM, exist_ok=True)
    cols = list(rows[0].keys())
    with open(os.path.join(BM, "B1_F1_F2_F4_RAW_BENCHMARK.csv"), "w", newline="", encoding="utf-8") as f:
        import csv
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    stat = {"schema": "qtt-graph-1.2/benchmark-stats/1.0", "experiment": "QTT-GRAPH-1.2-R3",
            "timing_boundary": "torch.cuda.synchronize -> manual_seed(101) -> t0 -> generate() -> "
                               "torch.cuda.synchronize -> t1 (identical for every mode)",
            "rtf_definition": "generation_wall_s / audio_duration_s",
            "n_note": "each sample is one independent generation in one independent cold process",
            "per_mode": {}, "speedups": {}, "equivalence": {}}
    for lab in ORDER:
        v = [r for r in rows if r["label"] == lab]
        if not v:
            continue
        w = [r["wall_s"] for r in v]
        msf = [r["ms_per_frame"] for r in v]
        procs = {}
        for r in v:
            procs.setdefault(r["process_tag"], []).append(r["wall_s"])
        stat["per_mode"][lab] = {
            "n_generations": len(w), "n_processes": len(procs),
            "wall_s": {"median": round(median(w), 3), "mean": round(mean(w), 3),
                       "sd": round(pstdev(w), 3) if len(w) > 1 else None,
                       "p95": round(sorted(w)[max(0, int(round(0.95 * len(w))) - 1)], 3),
                       "min": round(min(w), 3), "max": round(max(w), 3),
                       "ci95": ci95(w)},
            "ms_per_frame": {"median": round(median(msf), 3),
                             "mean": round(mean(msf), 3),
                             "sd": round(pstdev(msf), 3) if len(msf) > 1 else None},
            "frames": sorted({r["frames"] for r in v}),
            "audio_s": sorted({r["audio_s"] for r in v}),
            "rtf_median": round(median([r["rtf"] for r in v]), 4),
            "realtime_speed_median": round(median([r["realtime_speed"] for r in v]), 3),
            "frames_per_s_median": round(median([r["frames_per_s"] for r in v]), 3),
            "codes_sha256_set": sorted({r["codes_sha256"] for r in v}),
            "pcm_sha256_set": sorted({r["pcm_sha256"] for r in v}),
            "eos_all_zero": all(r["eos_in_codes"] == 0 for r in v),
            "peak_alloc_mb_median": (round(median([r["peak_alloc_mb"] for r in v]), 1)
                                     if all(r["peak_alloc_mb"] for r in v) else None),
            "per_process_wall_s": {k: [round(x, 3) for x in vv] for k, vv in procs.items()},
        }
    base = stat["per_mode"].get("B1")
    if base:
        for lab in ORDER[1:]:
            if lab not in stat["per_mode"]:
                continue
            stat["speedups"][f"{lab}_vs_B1"] = {
                "median_ratio": round(base["wall_s"]["median"] / stat["per_mode"][lab]["wall_s"]["median"], 4),
                "ratio_of_medians_note": "median(B1 wall) / median(mode wall)",
                "ms_saved_per_frame": round(base["ms_per_frame"]["median"] - stat["per_mode"][lab]["ms_per_frame"]["median"], 3),
                "total_s_saved_median": round(base["wall_s"]["median"] - stat["per_mode"][lab]["wall_s"]["median"], 3),
            }
        for a, b in (("F1", "B1"), ("F2", "F1"), ("F4", "F2"), ("F4", "B1")):
            if a in stat["per_mode"] and b in stat["per_mode"]:
                stat["speedups"][f"{a}_vs_{b}"] = round(
                    stat["per_mode"][b]["wall_s"]["median"] / stat["per_mode"][a]["wall_s"]["median"], 4)
    # ---- steady state (rep >= 1: excludes the generation that builds the graphs) ---- #
    stat["steady_state"] = {"definition": "reps 1..4 only; rep 0 is the generation in which the "
                                          "HIP graphs are captured/instantiated for F2/F4",
                            "per_mode": {}}
    for lab in ORDER:
        v = [r for r in rows if r["label"] == lab and r["rep"] >= 1]
        if not v:
            continue
        w = [r["wall_s"] for r in v]
        stat["steady_state"]["per_mode"][lab] = {
            "n": len(w), "median": round(median(w), 3), "mean": round(mean(w), 3),
            "sd": round(pstdev(w), 3) if len(w) > 1 else None,
            "p95": round(sorted(w)[max(0, int(round(0.95 * len(w))) - 1)], 3),
            "ci95": ci95(w),
            "ms_per_frame_median": round(median([r["ms_per_frame"] for r in v]), 3)}
    ss = stat["steady_state"]["per_mode"]
    if "F1" in ss:
        stat["steady_state"]["speedups"] = {
            f"{a}_vs_{b}": round(ss[b]["median"] / ss[a]["median"], 4)
            for a, b in (("F1", "B1"), ("F2", "B1"), ("F4", "B1"), ("F2", "F1"), ("F4", "F1"), ("F4", "F2"))
            if a in ss and b in ss}
    # ---- one-time graph construction cost, measured, per mode ---- #
    stat["graph_capture_cost_ms"] = {}
    for p in sorted(glob.glob(os.path.join(BM, "raw", "bench_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        if d.get("capture_ms"):
            stat["graph_capture_cost_ms"].setdefault(LABEL[d["backend"]], []).append(d["capture_ms"])
    stat["first_rep_penalty_s"] = {}
    for lab in ORDER:
        v0 = [r["wall_s"] for r in rows if r["label"] == lab and r["rep"] == 0]
        v1 = [r["wall_s"] for r in rows if r["label"] == lab and r["rep"] >= 1]
        if v0 and v1:
            stat["first_rep_penalty_s"][lab] = round(median(v0) - median(v1), 3)
    allh = sorted({r["codes_sha256"] for r in rows})
    stat["equivalence"] = {"codes_sha256": allh,
                           "single_codes_hash_across_all_modes_and_processes": len(allh) == 1,
                           "frames": sorted({r["frames"] for r in rows}),
                           "all_eos_zero": all(r["eos_in_codes"] == 0 for r in rows)}
    json.dump(stat, open(os.path.join(BM, "B1_F1_F2_F4_STATISTICS.json"), "w", encoding="utf-8"),
              indent=1)
    print(json.dumps({k: stat[k] for k in ("per_mode", "speedups", "equivalence")}, indent=1)[:6000])


if __name__ == "__main__":
    sys.exit(main())
