#!/usr/bin/env python
"""summarize_h2h.py — aggregate the raw samples of bench_h2h.py into the R8 head-to-head table.

Reads every research/QTT-GRAPH-1.0/benchmark/h2h_*.json and writes
  benchmark/h2h_summary.json   (all statistics)
  benchmark/h2h_summary.md     (the 13.1 table + rankings)

Statistics are computed over ALL samples of all processes (interleaved reps of p0, p1, ...):
median, P95 (nearest rank), bootstrap 95 % CI of the median (4000 resamples, fixed seed).
Speedup = median(official B1 generation time) / median(backend generation time) for the same
model + scenario; its CI comes from resampling both groups jointly.
Quality tier of a record: bit_exact iff its codec-token hash AND its PCM hash equal those of
the official B1 run of the same model / scenario / seed (the graph backends keep the RNG
stream, so same seed must give the same audio). Everything else is non-exact and can only be
Tier B / PENDING_HUMAN_REVIEW.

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
         "pred_graph": "F2 / H1 predictor graph", "talker_graph": "F3 / H2 talker step graph",
         "full_graph": "F4 / H3 full graph (one graph per frame)", "hybrid": "F5 / H4 hybrid (per request)"}
ORDER = ["official", "lean_eager", "pred_graph", "talker_graph", "full_graph", "hybrid"]
rng = np.random.default_rng(0)


def boot_med(x: np.ndarray, n: int = 4000) -> list[float]:
    if len(x) == 1:
        return [float(x[0]), float(x[0])]
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def boot_ratio(a: np.ndarray, b: np.ndarray, n: int = 4000) -> list[float]:
    """CI of median(a)/median(b)."""
    if len(a) == 1 or len(b) == 1:
        v = float(np.median(a) / np.median(b))
        return [round(v, 4), round(v, 4)]
    r = np.array([np.median(rng.choice(a, len(a))) / np.median(rng.choice(b, len(b))) for _ in range(n)])
    return [round(float(np.percentile(r, 2.5)), 4), round(float(np.percentile(r, 97.5)), 4)]


def main() -> int:
    files = sorted(glob.glob(os.path.join(BENCH, "h2h_*_*.json")))
    recs, meta = [], []
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        meta.append({"file": os.path.basename(f), "tag": d.get("tag"), "model": d.get("model"), "attn": d.get("attn"),
                     "load_s": d.get("load_s"), "icl_ref_encode_s": d.get("icl_ref_encode_s"),
                     "icl_prompt_policy": d.get("icl_prompt_policy"), "process_elapsed_min": d.get("process_elapsed_min"),
                     "records": len(d["records"]), "done": d.get("done"),
                     "warmup": [{"backend": w["backend"], "wall_s": w["wall_s"], "frames": w["frames"],
                                 "captured": (w.get("runtime") or {}).get("captured_this_run_ms")} for w in d["warmup"]]})
        for r in d["records"]:
            r["_model"], r["_attn"], r["_tag"] = d["model"], d["attn"], d["tag"]
            recs.append(r)
    if not recs:
        print("no records")
        return 1

    # reference hashes: official sdpa_math per (model, scenario, seed)
    ref = {(r["_model"], r["scenario"], r["seed"]): r for r in recs
           if r["backend"] == "official" and r["_attn"] == "sdpa_math"}
    groups: dict[tuple, list] = {}
    for r in recs:
        groups.setdefault((r["_model"], r["_attn"], r["scenario"], r["backend"]), []).append(r)
    table, rank_exact, rank_pending = [], [], []
    for (model, attn, scen, be), rs in sorted(groups.items()):
        is_b1 = be == "official" and attn == "sdpa_math"
        name = NAMES["official"] if is_b1 else ("B2 official (transformers eager attention)" if be == "official" else NAMES.get(be, be))
        wall = np.array([r["wall_s"] for r in rs])
        aud = np.array([r["audio_s"] for r in rs])
        fr = np.array([r["frames"] for r in rs])
        mpf = np.array([r["ms_per_frame"] for r in rs])
        fps = np.array([r["frames_per_s"] for r in rs])
        base = [r for r in recs if r["_model"] == model and r["scenario"] == scen and r["backend"] == "official"
                and r["_attn"] == "sdpa_math" and r["seed"] in {x["seed"] for x in rs}]
        bw = np.array([r["wall_s"] for r in base])
        exact = []
        for r in rs:
            k = (model, scen, r["seed"])
            if k in ref:
                exact.append(r["codes_sha256"] == ref[k]["codes_sha256"] and r["pcm_sha256"] == ref[k]["pcm_sha256"])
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
            "realtime_speed_ci95": None,
            "rtf": round(float(np.median(wall / aud)), 4),
            "speedup_vs_B1": (round(float(np.median(bw) / np.median(wall)), 3) if len(bw) and not is_b1 else None),
            "speedup_ci95": boot_ratio(bw, wall) if len(bw) and not is_b1 else None,
            "vram_allocated_mb_max": round(max(r["peak_vram"]["allocated_mb"] for r in rs), 1),
            "vram_reserved_mb_max": round(max(r["peak_vram"]["reserved_mb"] for r in rs), 1),
            "all_complete": all(r["complete"] for r in rs),
            "eos_in_codes": sorted({r["eos_in_codes"] for r in rs}),
            "bit_exact_records": int(sum(exact)), "compared_records": len(exact),
            "bit_exact": bool(exact) and all(exact),
            "cold_runs": sum(1 for r in rs if (r.get("runtime") or {}).get("captured_this_run_ms")),
            "capture_ms_first_run": next(({k: v for k, v in (r.get("runtime") or {}).get("captured_this_run_ms", {}).items()}
                                           for r in rs if (r.get("runtime") or {}).get("captured_this_run_ms")), {}),
            "grows_total": sum((r.get("runtime") or {}).get("grows", 0) for r in rs),
            "fallbacks": [f for r in rs for f in (r.get("runtime") or {}).get("fallbacks", [])],
            "wall_s_samples": [round(float(x), 3) for x in wall],
            "pcm_sha256_12": sorted({r["pcm_sha256"][:12] for r in rs}),
            "hybrid_decisions": (rs[0].get("runtime") or {}).get("hybrid_decisions"),
        }
        # realtime speed CI: resample pairs
        if len(rs) > 1:
            sp = np.array([np.median(aud[rng.choice(len(rs), len(rs))] / wall[rng.choice(len(rs), len(rs))]) for _ in range(2000)])
            row["realtime_speed_ci95"] = [round(float(np.percentile(sp, 2.5)), 4), round(float(np.percentile(sp, 97.5)), 4)]
        # break-even (frames) of the one-time capture against B1
        if row["speedup_vs_B1"] and row["capture_ms_first_run"] and len(bw):
            b_mpf = float(np.median([r["ms_per_frame"] for r in base]))
            saved = b_mpf - float(np.median(mpf))
            row["break_even_frames"] = (round(sum(row["capture_ms_first_run"].values()) / saved, 1) if saved > 0 else None)
        table.append(row)
        if not is_b1:
            (rank_exact if row["bit_exact"] else rank_pending).append(row)

    # B2 vs B1 (two official attention implementations)
    b2 = {}
    for (model, attn, scen, be), rs in groups.items():
        if be == "official" and attn == "eager":
            eq = []
            for r in rs:
                k = (model, scen, r["seed"])
                if k in ref:
                    eq.append(r["codes_sha256"] == ref[k]["codes_sha256"] and r["pcm_sha256"] == ref[k]["pcm_sha256"])
            b2[f"{model}/{scen}"] = {"bit_exact_vs_B1": bool(eq) and all(eq), "equal_records": int(sum(eq)), "n": len(eq)}
    out = {"files": meta, "table": table, "B2_eager_vs_B1": b2,
           "conventions": {"rtf": "generation_s / audio_s", "realtime_speed": "audio_s / generation_s",
                           "speedup": "median gen_s of B1 / median gen_s of backend, same model+scenario",
                           "ci": "bootstrap 95% of the median, 4000 resamples, seed 0"}}
    with open(os.path.join(BENCH, "h2h_summary.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    def sort_key(r):
        return (r["model"], r["scenario"], ORDER.index(r["backend"]) if r["backend"] in ORDER else 99, r["attn"])

    L = ["# QTT-GRAPH-1.0 — R8 head-to-head (real audio, interleaved, multi-process)", "",
         "Statistics over all samples of all processes. CI = bootstrap 95% of the median. "
         "Speedup = median generation time of B1 / backend (same model + scenario).", "",
         "| Model | Scenario | Backend | n | Generation time s (median [95% CI]) | Audio s | Real-time speed × | Speedup vs B1 [95% CI] | ms/frame | Peak VRAM GB (alloc / reserved) | Bit-exact vs B1 | Cold capture |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(table, key=sort_key):
        if r["speedup_vs_B1"]:
            sp = f"{r['speedup_vs_B1']} [{r['speedup_ci95'][0]}, {r['speedup_ci95'][1]}]"
            tier = f"{'YES' if r['bit_exact'] else 'no'} ({r['bit_exact_records']}/{r['compared_records']})"
            cold = f"{r['cold_runs']} run(s), {sum(r['capture_ms_first_run'].values()):.0f} ms"
        else:
            sp = "1.0 (reference)"
            tier = "reference"
            cold = "—"
        L.append(f"| {r['model']} | {r['scenario']} | {r['name']} | {r['n']} | "
                 f"{r['gen_s_median']} [{r['gen_s_ci95'][0]}, {r['gen_s_ci95'][1]}] | {r['audio_s_median']} | "
                 f"{r['realtime_speed']} | {sp} | {r['ms_per_frame_median']} | "
                 f"{r['vram_allocated_mb_max'] / 1024:.1f} / {r['vram_reserved_mb_max'] / 1024:.1f} | {tier} | {cold} |")
    L += ["", "## Ranking 1 — bit-exact (codec tokens AND PCM identical to B1 for the same seed)", ""]
    for r in sorted(rank_exact, key=lambda r: -r["speedup_vs_B1"]):
        L.append(f"- {r['model']} / {r['scenario']}: **{r['name']}** — {r['speedup_vs_B1']}× [{r['speedup_ci95'][0]}, {r['speedup_ci95'][1]}], "
                 f"{r['ms_per_frame_median']} ms/frame, {r['realtime_speed']}× realtime")
    L += ["", "## Ranking 2 — scientifically quality-qualified non-exact backends", "",
          "- none: no non-exact backend has passed human listening review (and no ASR / speaker-similarity evaluator is "
          "installed in this environment, so CER/WER could not be measured either).", "",
          "## Ranking 3 — non-exact, pending human review (Tier B at best)", ""]
    for r in sorted(rank_pending, key=lambda r: -r["speedup_vs_B1"]):
        L.append(f"- {r['model']} / {r['scenario']}: {r['name']} — {r['speedup_vs_B1']}× "
                 f"({r['bit_exact_records']}/{r['compared_records']} records bit-exact vs B1)")
    if any(not v["bit_exact_vs_B1"] for v in b2.values()):
        L.append("- B2 official (transformers *eager* attention): itself not bit-exact vs B1 — " + "; ".join(
            f"{k}: {v['equal_records']}/{v['n']} equal" for k, v in b2.items()))
    L += ["", "## Break-even of the one-time graph capture (frames)", ""]
    for r in sorted(table, key=sort_key):
        if r.get("break_even_frames") is not None and r["backend"] != "official":
            L.append(f"- {r['model']} / {r['scenario']} / {r['name']}: ~{r['break_even_frames']} frames "
                     f"(capture {sum(r['capture_ms_first_run'].values()):.0f} ms, saves {r['ms_per_frame_median']:.1f} vs B1)")
    L += ["", "## B2 (eager attention) vs B1 (MATH backend) — two official configurations", "", "```", json.dumps(b2, indent=1), "```"]
    with open(os.path.join(BENCH, "h2h_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
