"""summarize_formal_11S.py — QTS05/QTS06 formal-matrix statistics for QTT-GRAPH-1.1-S.

Input: the preregistered formal matrix (research/QTT-GRAPH-1.0/benchmark/h2h_{model}_sdpa_math_q{0..4}.json),
consumed under the admission rules frozen in research/QTT-GRAPH-1.1-S/configs/prereg_formal_11S.json:

  * only files with done=true; only complete records (natural EOS);
  * F4 records must contain NO fallback and NO in-record capture (warm only);
  * pairs are (model, scenario, seed, process tag) B1-vs-F4;
  * cold cost comes from the warmup runs' capture events; model load and ICL reference
    encoding are reported separately and never enter speedups;
  * cross-process B1 identity: same (scenario, seed) must give identical codes/PCM hashes
    in all 5 processes (determinism of the official baseline itself).

Statistics:
  * per-scenario paired speedup: median over 15 pairs; percentile bootstrap CI95 (4000, seed 0);
  * process-cluster bootstrap: resample the 5 process tags with replacement (4000, seed 1) —
    the honest unit of independence; within-process seeds are repeated measures;
  * PRIMARY target: geometric mean of the vd_short and vd_tech per-scenario paired medians >= 3.00x;
  * CI statements follow the prereg rule: "about 3x" vs "statistically proven >= 3x".

Output: research/QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json + .md
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
OUTD = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "benchmark")
TAGS = [f"q{i}" for i in range(5)]
SCEN = ["vd_short", "vd_tech", "base_short", "base_tech"]
ZN = {"vd_short": "VoiceDesign Short", "vd_tech": "VoiceDesign Technical",
      "base_short": "Base ICL Short", "base_tech": "Base ICL Technical"}
rng = np.random.default_rng(0)
crng = np.random.default_rng(1)


def boot_pairs(ratios, n=4000):
    x = np.asarray(ratios, dtype=float)
    if len(x) <= 1:
        return None
    m = np.array([np.median(rng.choice(x, len(x), replace=True)) for _ in range(n)])
    return [round(float(np.percentile(m, 2.5)), 4), round(float(np.percentile(m, 97.5)), 4)]


def cluster_boot(pairs_by_tag, n=4000):
    """Resample PROCESS TAGS with replacement; median of the pooled ratios."""
    tags = sorted(pairs_by_tag)
    if len(tags) <= 1:
        return None
    meds = []
    for _ in range(n):
        pick = [t for t in crng.choice(tags, len(tags), replace=True)]
        r = [x for t in pick for x in pairs_by_tag[t]]
        meds.append(np.median(r))
    return [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)]


def main() -> int:
    admitted, excluded, cold = [], [], {}
    for tag in TAGS:
        for model in ("voice-design", "base"):
            f = os.path.join(M10, "benchmark", f"h2h_{model}_sdpa_math_{tag}.json")
            if not os.path.exists(f):
                excluded.append({"file": os.path.basename(f), "reason": "missing"})
                continue
            d = json.load(open(f, encoding="utf-8"))
            if not d.get("done"):
                excluded.append({"file": os.path.basename(f), "reason": "done=false (crashed/incomplete process)"})
                continue
            for w in d.get("warmup", []):
                cap = (w.get("runtime") or {}).get("captured_this_run_ms") or {}
                if cap:
                    cold.setdefault((model, w["backend"]), []).append(
                        {"tag": tag, "capture_ms": cap, "total_ms": round(sum(cap.values()), 1)})
            for r in d["records"]:
                r["_tag"], r["_model"] = tag, model
                rt = r.get("runtime") or {}
                if not r.get("complete"):
                    excluded.append({"run": f"{tag}/{model}/{r['scenario']}/{r['backend']}/seed{r['seed']}",
                                     "reason": "complete=false (hit cap; not natural EOS)"})
                elif r["backend"] == "full_graph" and rt.get("fallbacks"):
                    excluded.append({"run": f"{tag}/{model}/{r['scenario']}/seed{r['seed']}",
                                     "reason": f"unplanned fallback: {rt['fallbacks']}"})
                elif r["backend"] == "full_graph" and rt.get("captured_this_run_ms"):
                    excluded.append({"run": f"{tag}/{model}/{r['scenario']}/seed{r['seed']}",
                                     "reason": "capture inside the formal record (cold); excluded from warm stats"})
                else:
                    admitted.append(r)

    b1 = {(r["_model"], r["scenario"], r["seed"], r["_tag"]): r for r in admitted if r["backend"] == "official"}
    scen_stats, all_pairs_vd = {}, []
    for scen in SCEN:
        model = "voice-design" if scen.startswith("vd") else "base"
        f4 = [r for r in admitted if r["_model"] == model and r["scenario"] == scen and r["backend"] == "full_graph"]
        pairs, exact, by_tag = [], [], {}
        for r in f4:
            base = b1.get((model, scen, r["seed"], r["_tag"]))
            if base is None:
                excluded.append({"run": f"{r['_tag']}/{scen}/seed{r['seed']}", "reason": "no B1 pair in same process"})
                continue
            ratio = base["wall_s"] / r["wall_s"]
            pairs.append(ratio)
            by_tag.setdefault(r["_tag"], []).append(ratio)
            exact.append({
                "seed": r["seed"], "tag": r["_tag"],
                "codes": r["codes_sha256"] == base["codes_sha256"], "pcm": r["pcm_sha256"] == base["pcm_sha256"],
                "frames": r["frames"] == base["frames"], "sr": r["sr"] == base["sr"],
                "complete": bool(r["complete"] and base["complete"]),
                "eos": r["eos_in_codes"] == base["eos_in_codes"]})
        b1w = [r["wall_s"] for r in admitted if r["_model"] == model and r["scenario"] == scen
               and r["backend"] == "official"]
        f4w = [r["wall_s"] for r in f4]
        scen_stats[scen] = {
            "model": model, "pairs": len(pairs),
            "b1_gen_s_median": round(float(np.median(b1w)), 3) if b1w else None,
            "f4_gen_s_median": round(float(np.median(f4w)), 3) if f4w else None,
            "audio_s_median": round(float(np.median([r["audio_s"] for r in f4])), 2) if f4 else None,
            "realtime_speed_median": round(float(np.median([r["realtime_speed"] for r in f4])), 4) if f4 else None,
            "rtf_median": round(float(np.median([r["rtf"] for r in f4])), 4) if f4 else None,
            "generated_frames_median": int(np.median([r["frames"] for r in f4])) if f4 else None,
            "speedup_paired_median": round(float(np.median(pairs)), 4) if pairs else None,
            "speedup_paired_ci95": boot_pairs(pairs),
            "speedup_cluster_ci95": cluster_boot(by_tag),
            "speedup_p95_of_pairs": round(float(np.percentile(pairs, 95)), 4) if pairs else None,
            "speedup_min_of_pairs": round(float(np.min(pairs)), 4) if pairs else None,
            "pair_ratios": [round(float(x), 4) for x in pairs],
            "per_process_median": {t: round(float(np.median(v)), 4) for t, v in sorted(by_tag.items())},
            "bit_exact_all": (all(e["codes"] and e["pcm"] and e["frames"] and e["sr"] and e["complete"] and e["eos"]
                                 for e in exact)) if exact else None,
            "bit_exact_detail": exact,
            "peak_vram_f4": {"allocated_mb": max((r["peak_vram"]["allocated_mb"] for r in f4), default=None),
                             "reserved_mb": max((r["peak_vram"]["reserved_mb"] for r in f4), default=None)},
        }
        if scen in ("vd_short", "vd_tech"):
            all_pairs_vd.extend(pairs)

    # cross-process B1 identity (official baseline determinism across 5 cold processes)
    xproc = {}
    for scen in SCEN:
        model = "voice-design" if scen.startswith("vd") else "base"
        ids = {}
        for r in admitted:
            if r["_model"] == model and r["scenario"] == scen and r["backend"] == "official":
                ids.setdefault(r["seed"], set()).add((r["codes_sha256"], r["pcm_sha256"]))
        xproc[scen] = {str(s): {"identical_across_processes": len(v) == 1} for s, v in ids.items()}

    geo = None
    if all(scen_stats[s]["speedup_paired_median"] for s in ("vd_short", "vd_tech")):
        geo = round(float(np.exp(np.mean(np.log([scen_stats[s]["speedup_paired_median"]
                                                 for s in ("vd_short", "vd_tech")])))), 4)
    correctness_all = all(v["bit_exact_all"] for v in scen_stats.values() if v["pairs"])
    target_perf = (geo is not None and geo >= 3.0)
    lows = [scen_stats[s]["speedup_paired_ci95"] for s in ("vd_short", "vd_tech")]
    ci_low_all_above_3 = all(c and c[0] >= 3.0 for c in lows)

    out = {
        "schema": "qtt-graph-1.1-S/formal-summary/1.0",
        "prereg": "research/QTT-GRAPH-1.1-S/configs/prereg_formal_11S.json",
        "admitted_records": len(admitted), "excluded": excluded,
        "cold_capture_costs": {f"{m}/{b}": v for (m, b), v in cold.items()},
        "scenarios": scen_stats,
        "cross_process_b1_identity": xproc,
        "primary": {
            "geomean_vd_short_vd_tech_paired": geo,
            "target_ge_3.00x": target_perf,
            "claim": ("statistically_proven_ge_3x" if (target_perf and ci_low_all_above_3)
                      else ("about_3x_point_estimate" if target_perf else "target_not_reached")),
            "ci_rule": "CI95 lower bounds: " + json.dumps(lows),
            "correctness_all_bit_exact": correctness_all,
        },
    }
    os.makedirs(OUTD, exist_ok=True)
    json.dump(out, open(os.path.join(OUTD, "formal_11S_summary.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)

    def ci(c):
        return f"[{c[0]}, {c[1]}]" if c else "N/A"
    L = ["# QTT-GRAPH-1.1-S formal head-to-head (preregistered matrix, 5 cold processes x 3 seeds)", "",
         f"Admitted records: {len(admitted)}; excluded: {len(excluded)} (see JSON). "
         "Primary = geometric mean of vd_short/vd_tech paired medians; processes are the independent units.", "",
         "| Model | Workload | Official B1 s | F4 s | Speedup (paired median) | CI95 (pairs) | CI95 (process-cluster) | Real-time speed | Bit-exact |",
         "|---|---|---|---|---|---|---|---|---|"]
    for s in SCEN:
        v = scen_stats[s]
        L.append(f"| {ZN[s].split()[0]} | {ZN[s]} | {v['b1_gen_s_median']} | {v['f4_gen_s_median']} | "
                 f"**{v['speedup_paired_median']}x** | {ci(v['speedup_paired_ci95'])} | {ci(v['speedup_cluster_ci95'])} | "
                 f"{v['realtime_speed_median']}x | {v['bit_exact_all']} ({v['pairs']}/{v['pairs']}) |")
    L += ["",
          f"**Primary performance target (geomean vd_short x vd_tech, warm, paired): {geo}x — "
          f"{'MET' if target_perf else 'NOT MET'}**; claim level: {out['primary']['claim']}.",
          f"**Primary correctness target: all F4 records bit-exact vs B1 (codes+PCM+frames+sr+EOS, natural EOS): "
          f"{'MET' if correctness_all else 'NOT MET'}**.",
          "", "## Per-process paired medians (independence check)", ""]
    for s in SCEN:
        L.append(f"- {s}: " + json.dumps(scen_stats[s]["per_process_median"]))
    L += ["", "## Cold capture cost (per process, per backend; lands in warmup, excluded from warm stats)", ""]
    for k, v in out["cold_capture_costs"].items():
        L.append(f"- {k}: " + "; ".join(f"{e['tag']} {e['total_ms']}ms {sorted(e['capture_ms'])}" for e in v))
    L += ["", "## Cross-process B1 identity (same scenario+seed across 5 processes)", "",
          "```json", json.dumps(xproc, indent=1), "```"]
    open(os.path.join(OUTD, "formal_11S_summary.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
