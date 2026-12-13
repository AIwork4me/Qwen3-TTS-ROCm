"""recompute_stats.py — QTT-GRAPH-1.1 / QGC02: recompute ALL formal statistics from the
QGC01 formal dataset manifest (121 records) under one frozen set of conventions.

Conventions (frozen BEFORE looking at results — QGC02):
  * Backend identity is canonical everywhere: B0/B1/B2/CTRL-lean/F2/F3/F4/F5.
  * Primary speedup = PAIRED statistic: for each candidate record, pair it with the B1
    record of the same (model, scenario, seed, process tag); ratio = B1 wall / candidate
    wall; speedup = median over pairs; CI95 = percentile bootstrap over pairs
    (4000 resamples, numpy seed 0). Ratio-of-medians (the R1 method) is reported
    alongside as `speedup_ratio_of_medians` for continuity.
  * vd_long (n=1 pair) is RESEARCH_SINGLE_SAMPLE: no CI is claimed.
  * ms/frame uses GENERATED frames: for Base ICL the recorded `frames` includes the
    reconstructed reference-prompt frames, so generated_frames = audio_s * sr / 1920.
  * realtime_speed = audio_s / wall_s (>1 faster than real time); RTF = 1/realtime.
  * Cold capture cost comes from the warm-up records' `captured_this_run_ms`
    (per bucket, per process, per backend) — never presented as a single number.

Writes benchmark/h2h_summary_v2.json + h2h_summary_v2.md under research/QTT-GRAPH-1.0/.
"""
from __future__ import annotations

import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
MANIFEST = os.path.join(REPO, "reports", "QTT-GRAPH-1.1", "FORMAL_DATASET_MANIFEST.json")
rng = np.random.default_rng(0)

ZN = {"B1": "B1 官方（sdpa+MATH）", "B2": "B2 官方（transformers eager）", "CTRL-lean": "对照：精简循环(无图)",
      "F2": "F2 predictor 图", "F3": "F3 talker 步图", "F4": "F4 融合单图", "F5": "F5 混合"}
ORDER = ["B1", "B2", "CTRL-lean", "F2", "F3", "F4", "F5"]


def boot_med(x, n=4000):
    if len(x) == 1:
        return None                          # single sample: no CI claimed
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def boot_pairs(ratios, n=4000):
    if len(ratios) == 1:
        return None
    x = np.asarray(ratios)
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def main() -> int:
    man = json.load(open(MANIFEST, encoding="utf-8"))
    recs = man["records"]
    assert all(r["evidence_class"] == "FORMAL_BENCHMARK" for r in recs)

    def key_seed(r):
        return (r["run_id"].split("/")[0], r["scenario"], r["seed"])   # model, scenario, seed

    def key_pair(r):
        return (r["run_id"].split("/")[0], r["scenario"], r["seed"], r["run_id"].split("/")[-1])  # + tag

    b1 = {key_pair(r): r for r in recs if r["backend"] == "B1"}
    # B2 ran in its own process; pair by seed only (timing comparison across processes)
    b1_by_seed = {}
    for r in recs:
        if r["backend"] == "B1":
            b1_by_seed.setdefault(key_seed(r), []).append(r)

    groups = {}
    for r in recs:
        groups.setdefault((r["run_id"].split("/")[0], r["scenario"], r["backend"]), []).append(r)

    table = []
    for (model, scen, be), rs in sorted(groups.items()):
        wall = np.array([r["wall_s"] for r in rs])
        aud = np.array([r["audio_s"] for r in rs])
        genf = np.array([r["generated_frames"] for r in rs], dtype=float)
        mspgf = wall * 1e3 / genf
        is_b1 = be == "B1"
        row = {
            "model": model, "scenario": scen, "backend": be, "name": ZN.get(be, be),
            "n": len(rs), "processes": sorted({r["run_id"].split("/")[-1] for r in rs}),
            "gen_s_median": round(float(np.median(wall)), 3), "gen_s_ci95": boot_med(wall.tolist()),
            "audio_s_median": round(float(np.median(aud)), 2),
            "generated_frames_median": int(np.median(genf)),
            "frames_recorded_median": int(np.median([r["frames"] for r in rs])),
            "ms_per_generated_frame_median": round(float(np.median(mspgf)), 2),
            "ms_per_generated_frame_ci95": boot_med(mspgf.tolist()),
            "realtime_speed_median": round(float(np.median(aud / wall)), 4),
            "rtf_median": round(float(np.median(wall / aud)), 4),
        }
        # pairing
        pairs, paired_ratios = [], []
        if not is_b1:
            for r in rs:
                if be == "B2":
                    cands = b1_by_seed.get(key_seed(r), [])
                    base = min(cands, key=lambda b: abs(b["wall_s"] - np.median([x["wall_s"] for x in cands]))) if cands else None
                else:
                    base = b1.get(key_pair(r))
                if base is not None:
                    pairs.append((r, base))
                    paired_ratios.append(base["wall_s"] / r["wall_s"])
            if pairs:
                row["pairs"] = len(pairs)
                row["speedup_paired_median"] = round(float(np.median(paired_ratios)), 3)
                row["speedup_paired_ci95"] = boot_pairs(paired_ratios)
            bw = np.array([b["wall_s"] for b in b1_by_seed.get((model, scen, rs[0]["seed"]), [])])
            allb1 = [b["wall_s"] for b in recs if b["backend"] == "B1"
                     and (b["run_id"].split("/")[0], b["scenario"]) == (model, scen)]
            if allb1:
                row["speedup_ratio_of_medians"] = round(float(np.median(allb1)) / float(np.median(wall)), 3)
            row["single_sample"] = len(pairs) <= 1 and scen == "vd_long"
        # bit-exact vs B1 same seed
        exact = []
        for r in rs:
            hit = None
            for b in b1_by_seed.get(key_seed(r), []):
                if (r["artifact_hash"]["codes_sha256"], r["artifact_hash"]["pcm_sha256"]) == \
                   (b["artifact_hash"]["codes_sha256"], b["artifact_hash"]["pcm_sha256"]):
                    hit = True
                    break
            exact.append(hit if hit is not None else (False if be != "B1" else None))
        if be == "B1":
            row["bit_exact_vs_B1"] = "reference"
        else:
            n_cmp = sum(1 for e in exact if e is not None)
            row["bit_exact_vs_B1"] = f"{sum(1 for e in exact if e)}/{n_cmp}"
        table.append(row)

    # capture-cost table from the raw files (warmup + formal records carry runtime.captured_this_run_ms)
    captures = {}
    import glob
    for f in glob.glob(os.path.join(M10, "benchmark", "h2h_*.json")):
        if "summary" in os.path.basename(f):
            continue
        d = json.load(open(f, encoding="utf-8"))
        tag, model, attn = d["tag"], d["model"], d["attn"]
        for w in d.get("warmup", []):
            c = (w.get("runtime") or {}).get("captured_this_run_ms") or {}
            if c:
                captures.setdefault(f"{model}/{attn}/{tag}/warmup/{w['backend']}", []).append(c)
        for r in d["records"]:
            c = (r.get("runtime") or {}).get("captured_this_run_ms") or {}
            if c:
                captures.setdefault(f"{model}/{attn}/{tag}/{r['scenario']}/{r['backend']}", []).append(c)

    out = {"schema": "QTT-GRAPH-1.1/h2h-summary-v2/1.0",
           "conventions": {
               "speedup_primary": "paired median: per (model,scenario,seed,process-tag) pair, B1 wall / candidate wall; median over pairs",
               "speedup_ci95": "percentile bootstrap over pairs, 4000 resamples, seed 0; n=1 -> null (single sample)",
               "ms_per_frame": "wall / GENERATED frames (base ICL: audio-derived; vd: recorded frames)",
               "realtime_speed": "audio_s / wall_s", "rtf": "wall_s / audio_s",
               "dataset": "reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json (QGC01 gate, 121 records)"},
           "table": table, "capture_costs": captures}
    with open(os.path.join(M10, "benchmark", "h2h_summary_v2.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, ensure_ascii=False)

    L = ["# QTT-GRAPH-1.1 — corrected formal statistics (QGC02, from the gated 121-record dataset)", "",
         "Speedup = paired median (B1/candidate per seed & process); CI = bootstrap over pairs.",
         "ms/frame = wall / GENERATED frames (Base ICL frames exclude the reference-prompt reconstruction).", "",
         "| Model | Scenario | Backend | n | pairs | Gen s (median [CI]) | Audio s | Gen frames | ms/gen-frame | Realtime × | Speedup (paired [CI]) | ratio-of-med | Bit-exact |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(table, key=lambda r: (r["model"], r["scenario"], ORDER.index(r["backend"]))):
        ci = r["gen_s_ci95"]
        ci_txt = f" [{ci[0]}, {ci[1]}]" if ci else ""
        sp = "—"
        if "speedup_paired_median" in r:
            c = r.get("speedup_paired_ci95")
            sp = f"{r['speedup_paired_median']}" + (f" [{c[0]}, {c[1]}]" if c else " (single sample)")
        L.append(f"| {r['model']} | {r['scenario']} | {r['name']} | {r['n']} | {r.get('pairs', '—')} | "
                 f"{r['gen_s_median']}{ci_txt} | "
                 f"{r['audio_s_median']} | {r['generated_frames_median']} | {r['ms_per_generated_frame_median']} | "
                 f"{r['realtime_speed_median']} | {sp} | {r.get('speedup_ratio_of_medians', '—')} | {r['bit_exact_vs_B1']} |")
    L += ["", "## Cold capture cost (actual capture events, per process / bucket)", ""]
    for k in sorted(captures):
        for c in captures[k]:
            L.append(f"- {k}: {json.dumps(c)}")
    with open(os.path.join(M10, "benchmark", "h2h_summary_v2.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    main()
