"""reconstruct_stats_final.py — QTT-GRAPH-1.1-S-FINAL / FINAL01 independent statistical
reconstruction. Written fresh (does NOT import summarize_formal_11S); reads ONLY the raw
formal records research/QTT-GRAPH-1.0/benchmark/h2h_{model}_sdpa_math_q[0-4].json and
re-derives every headline number and correctness claim from scratch.

Checks (mission FINAL01):
  C1  60 correctness pairs (B1+F4 per model/scenario/seed/process) — count and completeness
  C2  60/60 codes + native PCM bit-exact (+ frames, sr, natural EOS via complete & eos fields)
  C3  55 warm performance pairs; base_tech = 10 warm + 5 cold separated
  C4  VoiceDesign geomean (paired medians of vd_short, vd_tech) — expect 2.9536x
  C5  every pair speedup listed; paired median; process-cluster bootstrap CI95
  C6  realtime speed; actual sample rate; audio length; natural EOS; zero fallbacks
  C7  no smoke pollution (no max_new_tokens override, all complete, unique run ids)
  C8  Median(B1)/Median(F4) reported SEPARATELY from Median(paired speedup) — never conflated

Output: research/QTT-GRAPH-1.1-S/benchmark/final01_reconstruction.json (+ prints a table)
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
BENCH = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "benchmark")
OUTD = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "benchmark")
SCEN_MODEL = {"vd_short": "voice-design", "vd_tech": "voice-design",
              "base_short": "base", "base_tech": "base"}
rng = np.random.default_rng(12345)          # independent of the original scripts' seeds


def cluster_ci(pairs_by_tag, n=4000):
    tags = sorted(pairs_by_tag)
    if len(tags) <= 1:
        return None
    meds = []
    for _ in range(n):
        pick = list(rng.choice(tags, len(tags), replace=True))
        r = [x for t in pick for x in pairs_by_tag[t]]
        meds.append(float(np.median(r)))
    return [round(float(np.percentile(meds, 2.5)), 4), round(float(np.percentile(meds, 97.5)), 4)]


def main() -> int:
    files = sorted(glob.glob(os.path.join(BENCH, "h2h_voice-design_sdpa_math_q[0-4].json"))) + \
            sorted(glob.glob(os.path.join(BENCH, "h2h_base_sdpa_math_q[0-4].json")))
    assert len(files) == 10, f"expected 10 formal files, got {len(files)}"

    recs, c7 = [], {"max_new_tokens_overrides": 0, "incomplete_records": 0, "duplicate_ids": 0}
    seen = set()
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        assert d["done"] is True and d["attn"] == "sdpa_math"
        if d.get("max_new_tokens") is not None:
            c7["max_new_tokens_overrides"] += 1
        for r in d["records"]:
            uid = (d["model"], r["scenario"], r["seed"], r["backend"], d["tag"])
            if uid in seen:
                c7["duplicate_ids"] += 1
            seen.add(uid)
            if not r.get("complete"):
                c7["incomplete_records"] += 1
            r["_model"], r["_tag"] = d["model"], d["tag"]
            recs.append(r)
    c7["no_smoke_pollution"] = (c7["max_new_tokens_overrides"] == 0 and c7["duplicate_ids"] == 0)

    b1 = {(r["_model"], r["scenario"], r["seed"], r["_tag"]): r for r in recs if r["backend"] == "official"}
    f4 = [r for r in recs if r["backend"] == "full_graph"]

    # C1/C2/C3: pair every F4 record with its B1 twin and check bit-exactness
    pairs_all, exact_flags, cold = [], [], []
    per_scen = {}
    for r in f4:
        b = b1[(r["_model"], r["scenario"], r["seed"], r["_tag"])]
        cold_cap = bool((r.get("runtime") or {}).get("captured_this_run_ms"))
        if cold_cap:
            cold.append((r["_tag"], r["scenario"], r["seed"]))
        row = {
            "model": r["_model"], "scenario": r["scenario"], "seed": r["seed"], "tag": r["_tag"],
            "b1_wall": b["wall_s"], "f4_wall": r["wall_s"], "speedup": round(b["wall_s"] / r["wall_s"], 4),
            "warm": not cold_cap,
            "codes_eq": r["codes_sha256"] == b["codes_sha256"], "pcm_eq": r["pcm_sha256"] == b["pcm_sha256"],
            "frames_eq": r["frames"] == b["frames"], "sr_eq": r["sr"] == b["sr"],
            "sr": r["sr"], "audio_s": r["audio_s"], "b1_audio_s": b["audio_s"],
            "natural_eos": bool(r["complete"] and b["complete"]),
            "eos_eq": r["eos_in_codes"] == b["eos_in_codes"],
            "fallbacks": (r.get("runtime") or {}).get("fallbacks", []),
        }
        pairs_all.append(row)
        exact_flags.append(all((row["codes_eq"], row["pcm_eq"], row["frames_eq"], row["sr_eq"],
                                row["natural_eos"], row["eos_eq"], not row["fallbacks"])))
        per_scen.setdefault(r["scenario"], []).append(row)

    out = {
        "schema": "qtt-graph-1.1-S-final/reconstruction/1.0",
        "C1_pairs": len(pairs_all),
        "C2_bit_exact_60_of_60": (sum(exact_flags), len(exact_flags), bool(all(exact_flags))),
        "C3_warm_pairs": sum(1 for p in pairs_all if p["warm"]),
        "C3_cold_records": [{"tag": t, "scenario": s, "seed": sd} for t, s, sd in cold],
        "C7_smoke": c7,
        "zero_fallbacks": all(not p["fallbacks"] for p in pairs_all),
        "sample_rate_check": sorted({p["sr"] for p in pairs_all}),
        "audio_len_eq_b1_f4": all(abs(p["audio_s"] - p["b1_audio_s"]) < 1e-9 for p in pairs_all),
    }

    # C4/C5/C6/C8 per scenario: medians reported separately from paired-median speedup
    table = {}
    for scen, rows in per_scen.items():
        warm = [p for p in rows if p["warm"]]
        by_tag = {}
        for p in warm:
            by_tag.setdefault(p["tag"], []).append(p["speedup"])
        sp = [p["speedup"] for p in warm]
        b1m, f4m = float(np.median([p["b1_wall"] for p in warm])), float(np.median([p["f4_wall"] for p in warm]))
        table[scen] = {
            "n_collected": len(rows), "n_warm": len(warm),
            "median_B1_s": round(b1m, 3), "median_F4_s": round(f4m, 3),
            "ratio_of_medians": round(b1m / f4m, 4),
            "median_paired_speedup": round(float(np.median(sp)), 4),
            "paired_speedup_ci95_cluster": cluster_ci(by_tag),
            "min_pair": round(min(sp), 4), "max_pair": round(max(sp), 4),
            "realtime_speed_median": round(float(np.median([p["audio_s"] / p["f4_wall"] for p in warm])), 4),
            "all_warm_pairs_bit_exact": all(p["codes_eq"] and p["pcm_eq"] for p in warm),
            "pair_speedups": [p["speedup"] for p in warm],
        }
    out["C8_per_scenario"] = table
    geo = float(np.exp(np.mean(np.log([table[s]["median_paired_speedup"] for s in ("vd_short", "vd_tech")]))))
    out["C4_vd_geomean_paired_median"] = round(geo, 4)

    json.dump(out, open(os.path.join(OUTD, "final01_reconstruction.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("pairs:", out["C1_pairs"], "| bit-exact:", out["C2_bit_exact_60_of_60"],
          "| warm:", out["C3_warm_pairs"], "| cold:", len(cold))
    print("smoke:", c7, "| zero fallbacks:", out["zero_fallbacks"], "| sr:", out["sample_rate_check"])
    for s, v in table.items():
        print(f"{s:11s} median B1 {v['median_B1_s']:7.3f}s / F4 {v['median_F4_s']:6.3f}s | "
              f"ratio-of-medians {v['ratio_of_medians']:.4f} | PAIRED median {v['median_paired_speedup']:.4f} "
              f"cluster-CI {v['paired_speedup_ci95_cluster']} | realtime {v['realtime_speed_median']}x | "
              f"exact {v['all_warm_pairs_bit_exact']}")
    print("VD GEOMEAN (paired medians):", out["C4_vd_geomean_paired_median"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
