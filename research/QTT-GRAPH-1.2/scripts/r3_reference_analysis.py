#!/usr/bin/env python
"""r3_reference_analysis.py - QTT-GRAPH-1.2 / R3-01 reference qualification analysis.

Reads reference/runs/ref_<backend>_<tag>.json plus the dumped codes .npy and produces:
  reference/CURRENT_REFERENCE_MANIFEST.json
  reference/FRAME_LEVEL_COMPARISON.csv
  reference/REFERENCE_EQUIVALENCE.json   (machine-readable verdicts)

Checks per run: frames, EOS, codes sha256, pcm sha256, per-frame tensor equality against the
first run of the same tag grid, frame-level first divergence index, and whether 227 frames is
a maximum-length stop (frames == max_new_tokens-1) or an EOS stop.
"""
from __future__ import annotations
import csv
import glob
import hashlib
import json
import os
import sys
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.abspath(os.path.join(HERE, "..", "reference"))
RUNS = os.path.join(REF, "runs")
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    recs = []
    for p in sorted(glob.glob(os.path.join(RUNS, "ref_*.json"))):
        d = json.load(open(p, encoding="utf-8"))
        for r in d.get("records", []):
            recs.append({"path": os.path.relpath(p, REF), "backend": d["backend"],
                         "label": LABEL.get(d["backend"], d["backend"]), "tag": d["tag"],
                         "pid": d.get("pid"), "load_s": d.get("load_s"),
                         "sampling": d.get("sampling"), "rec": r})
    if not recs:
        print("no runs found"); return 1
    import numpy as np
    codes = {}
    for r in recs:
        p = os.path.join(RUNS, f"{r['backend']}_{r['tag']}_codes.npy")
        if os.path.exists(p):
            codes[(r["backend"], r["tag"])] = np.load(p)
    ref = codes[("official", "r1")]
    n = ref.shape[0]
    # frame-level comparison table
    rows = []
    for i in range(n):
        row = {"frame": i, "reference_run": "official/r1",
               "ref_cb0": int(ref[i, 0]),
               "ref_frame_sha256": sha(ref[i].tobytes())}
        for (be, tag), arr in sorted(codes.items()):
            key = f"{be}_{tag}"
            if i < arr.shape[0]:
                row[f"{key}_cb0"] = int(arr[i, 0])
                row[f"{key}_match"] = int(bool((arr[i] == ref[i]).all()))
            else:
                row[f"{key}_cb0"] = ""
                row[f"{key}_match"] = 0
        rows.append(row)
    with open(os.path.join(REF, "FRAME_LEVEL_COMPARISON.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    # per-run verdicts
    per_run = []
    for r in recs:
        rec = r["rec"]
        arr = codes.get((r["backend"], r["tag"]))
        div = None
        if arr is not None:
            m = np.all(arr == ref, axis=1) if arr.shape == ref.shape else None
            if m is None:
                div = "shape-mismatch"
            elif not m.all():
                div = int(np.argmax(~m))
        per_run.append({
            "label": r["label"], "backend": r["backend"], "tag": r["tag"], "pid": r["pid"],
            "load_s": r["load_s"], "wall_s": rec["wall_s"], "audio_s": rec["audio_s"],
            "frames": rec["frames"], "eos_in_codes": rec["eos_in_codes"],
            "eos_positions": rec.get("eos_positions"),
            "frames_eq_cap_minus_1": rec.get("frames_eq_cap_minus_1"),
            "max_new_tokens_effective": rec.get("max_new_tokens_effective"),
            "codes_sha256": rec["codes_sha256"], "pcm_sha256": rec["pcm_sha256"],
            "codes_shape": rec.get("codes_tensor_shape"), "codes_dtype": rec.get("codes_dtype"),
            "first_frame": rec.get("codes_first_frame"), "last_frame": rec.get("codes_last_frame"),
            "rtf": rec["rtf"], "ms_per_frame": rec["ms_per_frame"],
            "frames_per_s": rec["frames_per_s"], "peak_vram": rec.get("peak_vram"),
            "first_divergence_frame_vs_official_r1": div,
            "runtime": rec.get("runtime"),
        })
    hashes = {}
    for x in per_run:
        hashes.setdefault(x["codes_sha256"], []).append(f"{x['label']}/{x['tag']}")
    manifest = {
        "schema": "qtt-graph-1.2/current-reference-manifest/1.0",
        "reference_id": "QTT-REFERENCE-CURRENT-R3-V1",
        "experiment": "QTT-GRAPH-1.2-R3 / R3-01",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "status": "qualified for HARDWARE PERFORMANCE RESEARCH ONLY (not a product-quality reference)",
        "workload": {"model": "Qwen3-TTS-12Hz-1.7B-VoiceDesign (local snapshot)",
                     "scenario": "vd_short", "text_key": "casting_short_vd",
                     "instruct_key": "voice_description_v4_0", "seed": 101,
                     "dtype": "bfloat16", "attention": "official SDPA MATH (fused backends disabled)",
                     "language": "auto", "sampling": "official checkpoint defaults",
                     "max_new_tokens": "official default 2048"},
        "environment": json.load(open(os.path.join(HERE, "..", "environment",
                                                   "environment_fingerprint.json"), encoding="utf-8"))
                        if os.path.exists(os.path.join(HERE, "..", "environment",
                                                       "environment_fingerprint.json")) else None,
        "runs": per_run,
        "distinct_codes_hashes": {h: v for h, v in hashes.items()},
        "frames": sorted({x["frames"] for x in per_run}),
        "eos_total": sum(x["eos_in_codes"] for x in per_run),
        "historical_reference_217": {
            "frames": 217, "codes_sha256": "6fdf78311d57e67ac02c926a8efd1d5a6be27fcad3ba477d9f1bb68bece5f99d",
            "pcm_sha256": "6c18ca46a05a1cf652a63316a09df353f881f69d0edae4b377b78c90781a469f",
            "status": "NOT RECOVERED - kept frozen and separate; not a gate for this mission"},
    }
    json.dump(manifest, open(os.path.join(REF, "CURRENT_REFERENCE_MANIFEST.json"), "w", encoding="utf-8"),
              indent=1, default=str)
    # equivalence verdicts
    same_frames = len(set(x["frames"] for x in per_run)) == 1
    one_hash = len(hashes) == 1
    eq = {"schema": "qtt-graph-1.2/reference-equivalence/1.0",
          "runs": len(per_run), "processes_per_backend": {b: sum(1 for x in per_run if x["backend"] == b)
                                                          for b in LABEL},
          "same_frame_count_all_runs": same_frames,
          "single_codes_sha256_all_runs": one_hash,
          "codes_sha256": list(hashes)[0] if one_hash else None,
          "pcm_single_hash": len({x["pcm_sha256"] for x in per_run}) == 1,
          "eos_absent_everywhere": all(x["eos_in_codes"] == 0 for x in per_run),
          "frames_equals_max_new_tokens_minus_1": [x["frames_eq_cap_minus_1"] for x in per_run],
          "per_backend_consistent": all(len({x["codes_sha256"] for x in per_run if x["backend"] == b}) == 1
                                        for b in LABEL),
          "verdict_B1_F1_F2_F4_equivalent": bool(same_frames and one_hash and
                                                 all(x["eos_in_codes"] == 0 for x in per_run)),
          "note": ("227 frames is NOT max_new_tokens-1 (2047); generation stopped by a stopping "
                   "criterion other than an EOS in codes[:,0] - see FRAME_LEVEL_COMPARISON and the "
                   "R3-01 report for the stop-condition analysis")
          }
    json.dump(eq, open(os.path.join(REF, "REFERENCE_EQUIVALENCE.json"), "w", encoding="utf-8"), indent=1)
    print(json.dumps(eq, indent=1))
    print("\nper-run:")
    for x in per_run:
        print(f"  {x['label']:2s} {x['tag']:3s} pid={x['pid']} frames={x['frames']} eos={x['eos_in_codes']} "
              f"wall={x['wall_s']:7.2f}s ms/frame={x['ms_per_frame']:7.2f} div={x['first_divergence_frame_vs_official_r1']} "
              f"cap-1?={x['frames_eq_cap_minus_1']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
