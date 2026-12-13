#!/usr/bin/env python
"""quality_metrics.py — QTT-GRAPH-1.0 / R7 quality gates over the formal benchmark WAVs.

L1  fixed-trajectory attribution: see evidence/r3/verify_sdpa_math.json (T1-T8)
L2  codec tokens + raw PCM hashes vs the official B1 run of the same seed
L3  objective, model-free audio metrics and non-inferiority *red flags*
L4  human listening: artifacts/QTT-GRAPH-1.0/listening/ab.html (PENDING_HUMAN_REVIEW)

Evaluators NOT available in this environment (nothing was installed for this mission):
ASR (CER / WER) and speaker embedding (similarity) -> marked EVALUATOR_UNAVAILABLE.

Non-inferiority tolerances for the objective proxies were frozen on 2026-12-13 BEFORE any
formal result was viewed. They can only raise a red flag; they never approve a non-exact
backend (that needs human listening).

Usage: .venv/Scripts/python.exe research/QTT-GRAPH-1.0/scripts/quality_metrics.py
Output: research/QTT-GRAPH-1.0/quality/quality_report.json / .md
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
TOL = {  # frozen before results
    "duration_ratio": [0.90, 1.10],      # candidate audio seconds / official audio seconds
    "clipping_increase_max": 0.001,      # fraction of samples at |x| >= 0.999, candidate - official
    "voiced_ratio_diff_max": 0.05,       # fraction of 20 ms frames above -40 dBFS
    "f0_median_ratio": [0.90, 1.10],     # median F0 (Hz) over voiced frames
}


def metrics(path: str, sr: int) -> dict:
    import librosa
    y, sr = np.atleast_1d(np.asarray(__import__("soundfile").read(path, dtype="float32")[0])), sr
    if y.ndim > 1:
        y = y[0]
    hop = int(sr * 0.02)
    rms = librosa.feature.rms(y=y, frame_length=hop, hop_length=hop)[0]
    db = 20 * np.log10(np.maximum(rms, 1e-9))
    f0 = np.atleast_2d(librosa.yin(y, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=512))[0]
    rms512 = librosa.feature.rms(y=y, frame_length=1024, hop_length=512)[0]
    voiced = f0[:len(rms512)][rms512[:len(f0)] > 0.02]
    cent = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=1024, hop_length=512)[0]
    return {"audio_s": round(len(y) / sr, 3), "peak": round(float(np.abs(y).max()), 4),
            "rms_dbfs": round(float(20 * np.log10(np.sqrt(np.mean(y ** 2)) + 1e-12)), 2),
            "clipping_ratio": round(float(np.mean(np.abs(y) >= 0.999)), 6),
            "voiced_ratio": round(float(np.mean(db > -40)), 4),
            "f0_median_hz": round(float(np.median(voiced)), 1) if len(voiced) else None,
            "spectral_centroid_hz": round(float(np.median(cent)), 1), "dc_offset": round(float(y.mean()), 6)}


def main() -> int:
    recs = []
    for f in sorted(glob.glob(os.path.join(MISSION, "benchmark", "h2h_*.json"))):
        if "summary" in os.path.basename(f):
            continue
        d = json.load(open(f, encoding="utf-8"))
        for r in d["records"]:
            r["_model"], r["_attn"], r["_tag"] = d["model"], d["attn"], d["tag"]
            recs.append(r)
    if not recs:
        print("no benchmark records")
        return 1
    ref = {(r["_model"], r["scenario"], r["seed"]): r for r in recs if r["backend"] == "official" and r["_attn"] == "sdpa_math"}
    cache, rows = {}, []
    for r in sorted(recs, key=lambda r: (r["_model"], r["scenario"], r["_attn"], r["backend"], r["seed"])):
        key = (r["_model"], r["scenario"], r["backend"], r["_attn"], r["seed"])
        if r["backend"] == "official" and r["_attn"] != "sdpa_math":
            name = "B2 official (transformers eager attention)"
        elif r["backend"] == "official":
            name = "B1 official (sdpa + MATH backend)"
        else:
            name = r["backend"]
        p = os.path.join(REPO, r["wav"])
        m = cache.setdefault(r["pcm_sha256"], metrics(p, r["sr"])) if os.path.exists(p) else None
        rf = ref.get((r["_model"], r["scenario"], r["seed"]))
        row = {"model": r["_model"], "scenario": r["scenario"], "backend": name, "seed": r["seed"], "tag": r["_tag"],
               "frames": r["frames"], "samples_per_frame": r["samples_per_frame"], "complete": r["complete"],
               "codes_sha256_12": r["codes_sha256"][:12], "pcm_sha256_12": r["pcm_sha256"][:12], "wav": r["wav"],
               "L2": None, "L3": m, "red_flags": []}
        if rf is not None and not (r["backend"] == "official" and r["_attn"] == "sdpa_math"):
            same_codes = r["codes_sha256"] == rf["codes_sha256"]
            same_pcm = r["pcm_sha256"] == rf["pcm_sha256"]
            row["L2"] = {"codes_identical": same_codes, "pcm_identical": same_pcm,
                         "tier": "S (bit-exact: tokens + PCM)" if (same_codes and same_pcm) else "PENDING_HUMAN_REVIEW (non-exact)"}
            rm = cache.get(rf["pcm_sha256"]) or metrics(os.path.join(REPO, rf["wav"]), rf["sr"])
            cache[rf["pcm_sha256"]] = rm
            if not same_pcm:
                ratio = m["audio_s"] / max(rm["audio_s"], 1e-9)
                fl = []
                if not TOL["duration_ratio"][0] <= ratio <= TOL["duration_ratio"][1]:
                    fl.append(f"duration ratio {ratio:.3f}")
                if m["clipping_ratio"] - rm["clipping_ratio"] > TOL["clipping_increase_max"]:
                    fl.append("clipping increase")
                if abs(m["voiced_ratio"] - rm["voiced_ratio"]) > TOL["voiced_ratio_diff_max"]:
                    fl.append("voiced ratio")
                if m["f0_median_hz"] and rm["f0_median_hz"]:
                    fr = m["f0_median_hz"] / rm["f0_median_hz"]
                    if not TOL["f0_median_ratio"][0] <= fr <= TOL["f0_median_ratio"][1]:
                        fl.append(f"F0 ratio {fr:.3f}")
                row["L3_vs_official"] = {"duration_ratio": round(ratio, 4), "f0_ratio": round(m["f0_median_hz"] / rm["f0_median_hz"], 4) if (m["f0_median_hz"] and rm["f0_median_hz"]) else None,
                                         "official": rm}
                row["red_flags"] = fl
        else:
            row["L2"] = {"tier": "reference" if r["_attn"] == "sdpa_math" else "non-exact by construction (different attention math)"}
        rows.append(row)
    summary = {}
    for row in rows:
        s = summary.setdefault(f"{row['model']} | {row['scenario']} | {row['backend']}", {"n": 0, "bit_exact": 0, "red_flagged": 0, "incomplete": 0})
        s["n"] += 1
        s["bit_exact"] += int(bool(row["L2"] and row["L2"].get("tier", "").startswith("S")))
        s["red_flagged"] += int(bool(row["red_flags"]))
        s["incomplete"] += int(not row["complete"])
    out = {"tolerances_frozen_before_results": TOL,
           "evaluators": {"ASR_CER_WER": "EVALUATOR_UNAVAILABLE (no ASR model installed; nothing installed for this mission)",
                          "speaker_similarity": "EVALUATOR_UNAVAILABLE (no speaker embedding model installed)",
                          "human_listening": "PENDING_HUMAN_REVIEW (artifacts/QTT-GRAPH-1.0/listening/ab.html)"},
           "summary": summary, "records": rows}
    os.makedirs(os.path.join(MISSION, "quality"), exist_ok=True)
    json.dump(out, open(os.path.join(MISSION, "quality", "quality_report.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    L = ["# QTT-GRAPH-1.0 — quality report (R7)", "",
         f"- ASR (CER/WER): {out['evaluators']['ASR_CER_WER']}", f"- Speaker similarity: {out['evaluators']['speaker_similarity']}",
         f"- Human listening: {out['evaluators']['human_listening']}", "",
         "| Model / scenario / backend | n | bit-exact vs B1 (Tier S) | red-flagged (objective) | incomplete | median audio s | F0 median Hz (range) |",
         "|---|---|---|---|---|---|---|"]
    for k, s in summary.items():
        rs = [r for r in rows if f"{r['model']} | {r['scenario']} | {r['backend']}" == k and r["L3"]]
        aud = sorted(r["L3"]["audio_s"] for r in rs)
        f0 = sorted(r["L3"]["f0_median_hz"] for r in rs if r["L3"]["f0_median_hz"])
        L.append(f"| {k} | {s['n']} | {s['bit_exact']}/{s['n']} | {s['red_flagged']} | {s['incomplete']} | {aud[len(aud) // 2] if aud else '-'} | "
                 f"{f0[0] if f0 else '-'} – {f0[-1] if f0 else '-'} |")
    rf = [r for r in rows if r["red_flags"]]
    if rf:
        L += ["", "## Red flags (objective proxy outside the frozen tolerance)", ""]
        for r in rf:
            L.append(f"- {r['model']} / {r['scenario']} / {r['backend']} / seed {r['seed']}: {', '.join(r['red_flags'])}")
    open(os.path.join(MISSION, "quality", "quality_report.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    sys.exit(main())
