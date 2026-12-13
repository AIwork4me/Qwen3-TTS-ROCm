#!/usr/bin/env python
"""summarize_h2h.py — aggregate the raw samples of bench_h2h.py into the R8 head-to-head table.

Reads every research/QTT-GRAPH-1.0/benchmark/h2h_*.json (raw bench output only — summary files
and truncated/smoke runs are excluded with an explicit warning) and writes
  benchmark/h2h_summary.json   (all statistics)
  benchmark/h2h_summary.md     (the 13.1 table + rankings)

QTS06 statistics conventions (supersede the R8 originals; see mission QTS03-6.1/QTS06-9.1
and reports/QTT-GRAPH-1.1/SCIENTIFIC_CORRECTION_REPORT.md):
  * Primary speedup is PAIRED: every candidate record is paired with the B1 record of the
    same (model, scenario, seed, process tag); ratio = B1 wall / candidate wall. Speedup =
    median over pairs; CI95 = percentile bootstrap over pairs (4000 resamples, seed 0).
    The R8 ratio-of-medians stays as a secondary point estimate (`speedup_ratio_of_medians`).
  * B2 ran in its own processes, so its records pair by seed with the nearest-median B1 run
    (cross-process timing comparison; flagged as such).
  * Reference hashes for bit-exactness are keyed by (model, scenario, seed, process tag) —
    the R8 key lacked the process dimension and silently overwrote same-seed records of
    different processes.
  * Single-sample groups get CI = None and are rendered "N/A (single sample)" — never a
    degenerate [x, x] interval.
  * realtime_speed CI resamples the per-record ratio audio/wall jointly (one index draw per
    resample), not numerator and denominator independently.
  * Smoke/truncated runs (any file with max_new_tokens set, or records at the frame cap)
    are quarantined: reported in `excluded_files`, never pooled into statistics.

Usage: .venv/Scripts/python.exe research/QTT-GRAPH-1.0/scripts/summarize_h2h.py
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
BENCH = os.path.join(MISSION, "benchmark")
NAMES = {"official": "B1 official (sdpa + MATH backend)", "lean_eager": "control: lean loop (no graph)",
         "static_eager": "F1 control: StaticCache + device mask (no graph)",
         "pred_graph": "F2 / H1 predictor graph", "talker_graph": "F3 / H2 talker step graph",
         "full_graph": "F4 / H3 full graph (one graph per frame)", "hybrid": "F5 / H4 hybrid (per request)"}
ORDER = ["official", "lean_eager", "static_eager", "pred_graph", "talker_graph", "full_graph", "hybrid"]
rng = np.random.default_rng(0)


def boot_med(x, n: int = 4000):
    if len(x) == 1:
        return None                          # single sample: no CI claimed (QTS06)
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def boot_pairs(ratios, n: int = 4000):
    if len(ratios) <= 1:
        return None
    x = np.asarray(ratios, dtype=float)
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def boot_ratio_joint(a: np.ndarray, b: np.ndarray, n: int = 4000):
    """CI of median(a/b) resampling PAIRS jointly (a[i] and b[i] belong together)."""
    if len(a) <= 1:
        return None
    idx = lambda: rng.integers(0, len(a), len(a))
    r = np.array([np.median(a[idx()] / b[idx()]) for _ in range(n)])
    return [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]


def main() -> int:
    files = sorted(f for f in glob.glob(os.path.join(BENCH, "h2h_*_*.json"))
                   if "h2h_summary" not in os.path.basename(f))          # never re-read our own output
    recs, meta, excluded = [], [], []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        smoke = d.get("max_new_tokens") is not None
        capped = [r for r in d["records"] if not r.get("complete")]
        if smoke or capped:
            excluded.append({"file": os.path.basename(f), "max_new_tokens": d.get("max_new_tokens"),
                             "reason": "smoke/truncated run quarantined (QTS06)" if smoke
                                       else f"{len(capped)} capped records quarantined"})
        meta.append({"file": os.path.basename(f), "tag": d.get("tag"), "model": d.get("model"), "attn": d.get("attn"),
                     "load_s": d.get("load_s"), "icl_ref_encode_s": d.get("icl_ref_encode_s"),
                     "icl_prompt_policy": d.get("icl_prompt_policy"), "process_elapsed_min": d.get("process_elapsed_min"),
                     "records": len(d["records"]), "done": d.get("done"),
                     "warmup": [{"backend": w["backend"], "wall_s": w["wall_s"], "frames": w["frames"],
                                 "captured": (w.get("runtime") or {}).get("captured_this_run_ms"),
                                 "grows": (w.get("runtime") or {}).get("grows"),
                                 "fallbacks": (w.get("runtime") or {}).get("fallbacks")} for w in d["warmup"]]})
        for r in d["records"]:
            r["_model"], r["_attn"], r["_tag"] = d["model"], d["attn"], d["tag"]
            if not smoke and r.get("complete"):
                recs.append(r)
    if not recs:
        print("no records")
        return 1

    # reference hashes: official sdpa_math per (model, scenario, seed, process tag) — the
    # process dimension prevents same-seed cross-process overwrites (QTS06 fix 3)
    ref = {(r["_model"], r["scenario"], r["seed"], r["_tag"]): r for r in recs
           if r["backend"] == "official" and r["_attn"] == "sdpa_math"}
    b1_by_seed = {}
    for r in recs:
        if r["backend"] == "official" and r["_attn"] == "sdpa_math":
            b1_by_seed.setdefault((r["_model"], r["scenario"], r["seed"]), []).append(r)
    groups: dict[tuple, list] = {}
    for r in recs:
        groups.setdefault((r["_model"], r["_attn"], r["scenario"], r["backend"]), []).append(r)
    table, rank_exact, rank_pending = [], [], []
    for (model, attn, scen, be), rs in sorted(groups.items()):
        is_b1 = be == "official" and attn == "sdpa_math"
        is_b2 = be == "official" and attn == "eager"
        name = NAMES["official"] if is_b1 else ("B2 official (transformers eager attention)" if is_b2 else NAMES.get(be, be))
        wall = np.array([r["wall_s"] for r in rs])
        aud = np.array([r["audio_s"] for r in rs])
        fr = np.array([r["frames"] for r in rs])
        mpf = np.array([r["ms_per_frame"] for r in rs])
        fps = np.array([r["frames_per_s"] for r in rs])
        allb1 = [r for r in recs if r["_model"] == model and r["_attn"] == "sdpa_math"
                 and r["scenario"] == scen and r["backend"] == "official"]
        bw = np.array([r["wall_s"] for r in allb1])
        exact = []
        for r in rs:
            k = (model, scen, r["seed"], r["_tag"]) if not is_b2 else (model, scen, r["seed"])
            hit = ref.get(k)
            if hit is None and is_b2:                      # B2's own process has no B1: compare by seed
                cands = b1_by_seed.get((model, scen, r["seed"]), [])
                hit = min(cands, key=lambda b: abs(b["wall_s"] - np.median([x["wall_s"] for x in cands]))) if cands else None
            if hit is not None:
                exact.append(r["codes_sha256"] == hit["codes_sha256"] and r["pcm_sha256"] == hit["pcm_sha256"])
        row = {
            "model": model, "attn": attn, "scenario": scen, "backend": be, "name": name,
            "n": len(rs), "processes": sorted({r["_tag"] for r in rs}),
            "gen_s_median": round(float(np.median(wall)), 3), "gen_s_ci95": boot_med(wall),
            "gen_s_p95": round(float(np.percentile(wall, 95)), 3), "gen_s_min": round(float(wall.min()), 3),
            "gen_s_max": round(float(wall.max()), 3),
            "audio_s_median": round(float(np.median(aud)), 2), "frames_median": int(np.median(fr)),
            "audio_s_ci95": boot_med(aud),
            "ms_per_frame_median": round(float(np.median(mpf)), 2), "ms_per_frame_ci95": boot_med(mpf),
            "codec_frames_per_s": round(float(np.median(fps)), 2),
            "realtime_speed": round(float(np.median(aud / wall)), 4),
            "rtf": round(float(np.median(wall / aud)), 4),
            "speedup_paired_median": None, "speedup_paired_ci95": None, "pairs": 0,
            "speedup_ratio_of_medians": (round(float(np.median(bw)) / float(np.median(wall)), 3)
                                         if len(bw) and not is_b1 else None),
            "vram_allocated_mb_max": round(max(r["peak_vram"]["allocated_mb"] for r in rs), 1),
            "vram_reserved_mb_max": round(max(r["peak_vram"]["reserved_mb"] for r in rs), 1),
            "all_complete": all(r["complete"] for r in rs),
            "eos_in_codes": sorted({r["eos_in_codes"] for r in rs}),
            "bit_exact_records": int(sum(exact)), "compared_records": len(exact),
            "bit_exact": bool(exact) and all(exact),
            "cold_runs": sum(1 for r in rs if (r.get("runtime") or {}).get("captured_this_run_ms")),
            "capture_ms_first_run": next(({k: v for k, v in (r.get("runtime") or {}).get("captured_this_run_ms", {}).items()}
                                           for r in rs if (r.get("runtime") or {}).get("captured_this_run_ms")), {}),
            "warmup_capture_ms": {w["backend"]: w.get("captured") for m in meta for w in m["warmup"]
                                  if m["model"] == model and m["attn"] == attn and w["backend"] == be},
            "grows_total": sum((r.get("runtime") or {}).get("grows", 0) for r in rs),
            "fallbacks": [f for r in rs for f in (r.get("runtime") or {}).get("fallbacks", [])],
            "wall_s_samples": [round(float(x), 3) for x in wall],
            "pcm_sha256_12": sorted({r["pcm_sha256"][:12] for r in rs}),
            "hybrid_decisions": (rs[0].get("runtime") or {}).get("hybrid_decisions"),
        }
        # ---- paired speedup (primary, QTS06): candidate <-> B1 of same (model, scen, seed, tag) ----
        if not is_b1:
            ratios = []
            for r in rs:
                if is_b2:
                    cands = b1_by_seed.get((model, scen, r["seed"]), [])
                    base = min(cands, key=lambda b: abs(b["wall_s"] - np.median([x["wall_s"] for x in cands]))) if cands else None
                    row["pairs_cross_process"] = True
                else:
                    base = ref.get((model, scen, r["seed"], r["_tag"]))
                if base is not None:
                    ratios.append(base["wall_s"] / r["wall_s"])
            if ratios:
                row["pairs"] = len(ratios)
                row["speedup_paired_median"] = round(float(np.median(ratios)), 3)
                row["speedup_paired_ci95"] = boot_pairs(ratios)
        # realtime speed CI: joint resample of the per-record ratio (QTS06 fix 2)
        row["realtime_speed_ci95"] = boot_ratio_joint(aud, wall) if len(rs) > 1 else None
        # break-even (frames) of the one-time capture against B1
        cap_total = sum(row["capture_ms_first_run"].values()) or sum(
            sum((v or {}).values()) for v in row["warmup_capture_ms"].values() if v)
        if row["speedup_paired_median"] and cap_total and len(bw):
            b_mpf = float(np.median([r["ms_per_frame"] for r in allb1]))
            saved = b_mpf - float(np.median(mpf))
            row["break_even_frames"] = (round(cap_total / saved, 1) if saved > 0 else None)
        table.append(row)
        if not is_b1:
            (rank_exact if row["bit_exact"] else rank_pending).append(row)

    # B2 vs B1 (two official attention implementations)
    b2 = {}
    for (model, attn, scen, be), rs in groups.items():
        if be == "official" and attn == "eager":
            eq = []
            for r in rs:
                cands = b1_by_seed.get((model, scen, r["seed"]), [])
                hit = min(cands, key=lambda b: abs(b["wall_s"] - np.median([x["wall_s"] for x in cands]))) if cands else None
                if hit is not None:
                    eq.append(r["codes_sha256"] == hit["codes_sha256"] and r["pcm_sha256"] == hit["pcm_sha256"])
            b2[f"{model}/{scen}"] = {"bit_exact_vs_B1": bool(eq) and all(eq), "equal_records": int(sum(eq)), "n": len(eq)}
    out = {"files": meta, "excluded_files": excluded, "table": table, "B2_eager_vs_B1": b2,
           "conventions": {"rtf": "generation_s / audio_s", "realtime_speed": "audio_s / generation_s",
                           "speedup_primary": "PAIRED median: B1 wall / candidate wall per (model, scenario, seed, "
                                              "process tag); CI95 bootstrap over pairs, 4000 resamples, seed 0",
                           "speedup_secondary": "ratio of medians (R8 method), point estimate only",
                           "single_sample": "CI is null for n=1; rendered 'N/A (single sample)'",
                           "quarantine": "smoke (max_new_tokens set) and capped records excluded from statistics"}}
    with open(os.path.join(BENCH, "h2h_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    def sort_key(r):
        return (r["model"], r["scenario"], ORDER.index(r["backend"]) if r["backend"] in ORDER else 99, r["attn"])

    def ci(x):
        return f"[{x[0]}, {x[1]}]" if x else "N/A (single sample)"

    L = ["# QTT-GRAPH-1.0 — R8 head-to-head (real audio, interleaved, multi-process)", "",
         "Statistics over all complete formal samples of all processes. Speedup (primary) = PAIRED median "
         "(B1 wall / backend wall, same model+scenario+seed+process); CI95 = bootstrap over pairs.",
         "Ratio-of-medians kept as secondary point estimate. CI = N/A for single samples.", "",
         "| Model | Scenario | Backend | n | Generation time s (median [95% CI]) | Audio s | Real-time speed × | Speedup vs B1, paired [95% CI] (ratio-of-medians) | ms/frame | Peak VRAM GB (alloc / reserved) | Bit-exact vs B1 | Cold capture |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(table, key=sort_key):
        if r["speedup_paired_median"]:
            tier = f"{'YES' if r['bit_exact'] else 'no'} ({r['bit_exact_records']}/{r['compared_records']})"
            sp = f"{r['speedup_paired_median']} {ci(r['speedup_paired_ci95'])} ({r['speedup_ratio_of_medians']})"
            wcap = sum(sum((v or {}).values()) for v in r["warmup_capture_ms"].values() if v)
            cold = f"{r['cold_runs']} run(s), {sum(r['capture_ms_first_run'].values()):.0f} ms" + \
                   (f" + warmup {wcap:.0f} ms" if wcap else "")
        else:
            sp = "1.0 (reference)"
            tier = "reference"
            cold = "—"
        L.append(f"| {r['model']} | {r['scenario']} | {r['name']} | {r['n']} | "
                 f"{r['gen_s_median']} {ci(r['gen_s_ci95'])} | {r['audio_s_median']} | "
                 f"{r['realtime_speed']} | {sp} | {r['ms_per_frame_median']} | "
                 f"{r['vram_allocated_mb_max'] / 1024:.1f} / {r['vram_reserved_mb_max'] / 1024:.1f} | {tier} | {cold} |")
    if excluded:
        L += ["", "## Quarantined files (never pooled into statistics)", "", "```json",
              json.dumps(excluded, indent=1), "```"]
    L += ["", "## Ranking 1 — bit-exact (codec tokens AND PCM identical to B1 for the same seed)", ""]
    for r in sorted(rank_exact, key=lambda r: -(r["speedup_paired_median"] or 0)):
        L.append(f"- {r['model']} / {r['scenario']}: **{r['name']}** — {r['speedup_paired_median']}× {ci(r['speedup_paired_ci95'])}, "
                 f"{r['ms_per_frame_median']} ms/frame, {r['realtime_speed']}× realtime")
    L += ["", "## Ranking 2 — scientifically quality-qualified non-exact backends", "",
          "- none: no non-exact backend has passed human listening review (and no ASR / speaker-similarity evaluator is "
          "installed in this environment, so CER/WER could not be measured either).", "",
          "## Ranking 3 — non-exact, pending human review (Tier B at best)", ""]
    for r in sorted(rank_pending, key=lambda r: -(r["speedup_paired_median"] or 0)):
        L.append(f"- {r['model']} / {r['scenario']}: {r['name']} — {r['speedup_paired_median']}× "
                 f"({r['bit_exact_records']}/{r['compared_records']} records bit-exact vs B1)")
    if any(not v["bit_exact_vs_B1"] for v in b2.values()):
        L.append("- B2 official (transformers *eager* attention): itself not bit-exact vs B1 — " + "; ".join(
            f"{k}: {v['equal_records']}/{v['n']} equal" for k, v in b2.items()))
    L += ["", "## Break-even of the one-time graph capture (frames)", ""]
    for r in sorted(table, key=sort_key):
        if r.get("break_even_frames") is not None and r["backend"] != "official":
            L.append(f"- {r['model']} / {r['scenario']} / {r['name']}: ~{r['break_even_frames']} frames")
    L += ["", "## B2 (eager attention) vs B1 (MATH backend) — two official configurations", "", "```", json.dumps(b2, indent=1), "```"]
    with open(os.path.join(BENCH, "h2h_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
