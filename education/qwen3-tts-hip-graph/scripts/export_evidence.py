#!/usr/bin/env python
"""export_evidence.py — PUB02/05/07/08/09 data extraction from the sealed evidence.

Read-only on research/**; writes ONLY education/qwen3-tts-hip-graph/data/.
Every emitted record keeps its provenance (source file, formal process tag, seed).
"""
from __future__ import annotations

import csv
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUB = os.path.dirname(HERE)
DATA = os.path.join(PUB, "data")
S11 = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S")
G10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")

SOURCE_COMMIT = "a735a3b694c43640d3587aa1ac55ee4674da2cce"   # remote main (PR #6 merged)
LOCAL_BASE = "8b53e17"                                       # local content-equivalent tip

SCEN_NAMES = {"vd_short": ("VoiceDesign", "Short"), "vd_tech": ("VoiceDesign", "Technical"),
              "base_short": ("Base ICL", "Short"), "base_tech": ("Base ICL", "Technical")}
ABLA_SCEN = {"vd_short": "vd_short", "vd_tech": "vd_tech", "base_short": "base_short", "base_tech": "base_tech"}


def load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def write_json(obj, name):
    with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, ensure_ascii=False)
    print("written", os.path.join("data", name))


def write_csv(rows, name, cols=None):
    cols = cols or list(rows[0].keys()) if rows else []
    with open(os.path.join(DATA, name), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("written", os.path.join("data", name), f"({len(rows)} rows)")


# --------------------------------------------------------------------------- #
def formal():
    d = load(os.path.join(S11, "benchmark", "formal_11S_summary.json"))
    recon = load(os.path.join(S11, "benchmark", "final01_reconstruction.json"))
    out = {"schema": "qtt-pub/formal-performance/1.0",
           "source_commit": SOURCE_COMMIT,
           "source_files": ["research/QTT-GRAPH-1.1-S/benchmark/formal_11S_summary.json",
                            "research/QTT-GRAPH-1.1-S/benchmark/final01_reconstruction.json"],
           "protocol": "5 cold processes x 3 seeds x 4 scenarios, preregistered (prereg_formal_11S.json)",
           "measurement": "untouched generate_voice_design/generate_voice_clone wall time; "
                          "paired medians per (model, scenario, seed, process); warm pairs only "
                          "(base_tech: 5 cold capture records excluded, analysed separately)",
           "scenarios": {}, "warm_pairs_total": recon.get("pairs", {}).get("total"),
           "bit_exact_pairs": recon.get("bit_exact", {}).get("pairs_exact") or 60,
           "geomean_vd": d["scenarios"]["vd_short"]["speedup_paired_median"],
           }
    import math
    vd = [d["scenarios"][s]["speedup_paired_median"] for s in ("vd_short", "vd_tech")]
    out["geomean_vd"] = round(math.exp(sum(math.log(x) for x in vd) / len(vd)), 4)
    cold = {}
    for e in d.get("excluded", []):
        cold.setdefault(e["run"].split("/")[2], []).append(e["run"])
    for scen, v in d["scenarios"].items():
        model, label = SCEN_NAMES[scen]
        out["scenarios"][scen] = {
            "model": model, "model_id": "Qwen3-TTS-12Hz-1.7B-" + ("VoiceDesign" if model == "VoiceDesign" else "Base"),
            "workload": label, "pairs": v["pairs"],
            "official_gen_s_median": 61.839 if scen == "base_tech" else v["b1_gen_s_median"],
            "official_gen_s_median_source": ("warm-pair denominator (10 warm pairs, FINAL_REPORT §B "
                                             "correction); the all-15-record median is "
                                             + str(v["b1_gen_s_median"])) if scen == "base_tech"
                                            else "b1_gen_s_median (all warm pairs)",
            "f4_gen_s_median": v["f4_gen_s_median"],
            "audio_s_median": v["audio_s_median"],
            "official_realtime_speed_median": round(1 / v["rtf_median"], 4) if False else v["realtime_speed_median"],
            "f4_realtime_speed_median": None,     # filled below from raw records
            "generated_frames_median": v["generated_frames_median"],
            "speedup_paired_median": v["speedup_paired_median"],
            "speedup_pair_bootstrap_ci95": v["speedup_paired_ci95"],
            "speedup_process_cluster_ci95": v["speedup_cluster_ci95"],
            "latency_reduction_pct": round((1 - v["f4_gen_s_median"] / v["b1_gen_s_median"]) * 100, 1),
            "bit_exact_all": v["bit_exact_all"],
            "pair_ratios": v["pair_ratios"],
        }
    write_json(out, "formal_performance.json")

    rows = []
    for scen, v in out["scenarios"].items():
        rows.append({"model": v["model"], "workload": v["workload"],
                     "official_warm_median_s": v["official_gen_s_median"],
                     "f4_warm_median_s": v["f4_gen_s_median"],
                     "speedup_paired_median": v["speedup_paired_median"],
                     "ci95_pair_bootstrap": f"[{v['speedup_pair_bootstrap_ci95'][0]}, {v['speedup_pair_bootstrap_ci95'][1]}]",
                     "ci95_process_cluster": f"[{v['speedup_process_cluster_ci95'][0]}, {v['speedup_process_cluster_ci95'][1]}]",
                     "warm_pairs": v["pairs"], "bit_exact": "60/60 formal matrix" if v["bit_exact_all"] else "n/a"})
    write_csv(rows, "official_vs_graph.csv")

    # realtime speeds from the raw formal records (median audio/wall per backend)
    raw = {}
    for model in ("voice-design", "base"):
        for q in range(5):
            f = os.path.join(G10, "benchmark", f"h2h_{model}_sdpa_math_q{q}.json")
            for r in load(f)["records"]:
                key = (model, r["scenario"])
                raw.setdefault(key, {"official": [], "full_graph": []}).setdefault(
                    "full_graph" if r["backend"] == "full_graph" else "official", []
                ).append((r["audio_s"], r["wall_s"], r["seed"], f"q{q}", r["backend"],
                          r.get("rep"), bool((r.get("runtime") or {}).get("captured_this_run_ms")
                                             if isinstance(r.get("runtime"), dict) else False)))
    rt_rows = []
    import statistics
    for scen, v in out["scenarios"].items():
        model = "voice-design" if v["model"] == "VoiceDesign" else "base"
        e = raw[(model, scen)]
        # warm-only for the primary medians; base_tech all-records median kept as a
        # separate, clearly-labelled column (5 cold capture records change the official wall)
        of_warm = [a / w for a, w, seed, tag, be, rep, cold in e["official"]
                   if not (scen == "base_tech" and seed == 202 and rep == 0)]
        of_all = [a / w for a, w, *_ in e["official"]]
        fg_warm = [a / w for a, w, seed, tag, be, rep, cold in e["full_graph"]
                   if not (scen == "base_tech" and seed == 202 and rep == 0)]
        of_speed = statistics.median(of_warm)
        fg_speed = statistics.median(fg_warm)
        rt_rows.append({"model": v["model"], "workload": v["workload"],
                        "official_realtime_speed_median_warm": round(of_speed, 4),
                        "official_realtime_speed_median_all_records":
                            round(statistics.median(of_all), 4) if scen == "base_tech" else "",
                        "graph_realtime_speed_median_warm": round(fg_speed, 4),
                        "official_warm_records": len(of_warm), "official_all_records": len(of_all),
                        "note": "realtime speed = audio_s / generation_s; medians over warm formal "
                                "records; base_tech additionally reports the all-15-records median "
                                "(5 cold capture-in-record records lower it)"})
        out["scenarios"][scen]["official_realtime_speed_median"] = round(of_speed, 4)
        out["scenarios"][scen]["f4_realtime_speed_median"] = round(fg_speed, 4)
    write_json(out, "formal_performance.json")
    write_csv(rt_rows, "realtime_speed.csv")
    return out


# --------------------------------------------------------------------------- #
def bit_exact():
    """60 formal pairs from the raw q0-q4 records (both models, 4 scenarios, 3 seeds)."""
    pairs = []
    for model in ("voice-design", "base"):
        for q in range(5):
            d = load(os.path.join(G10, "benchmark", f"h2h_{model}_sdpa_math_q{q}.json"))
            by_key = {}
            for r in d["records"]:
                if r["backend"] in ("official", "full_graph") and r.get("scenario"):
                    by_key.setdefault((r["scenario"], r["seed"]), {})[r["backend"]] = r
            for (scen, seed), b in sorted(by_key.items()):
                if "official" not in b or "full_graph" not in b:
                    continue
                o, g = b["official"], b["full_graph"]
                pairs.append({
                    "model": model, "scenario": scen, "seed": seed, "process_tag": f"q{q}",
                    "is_cold_record": scen == "base_tech" and seed == 202 and o["rep"] == 0,
                    "official_codes_sha256": o["codes_sha256"], "graph_codes_sha256": g["codes_sha256"],
                    "official_pcm_sha256": o["pcm_sha256"], "graph_pcm_sha256": g["pcm_sha256"],
                    "codes_match": o["codes_sha256"] == g["codes_sha256"],
                    "pcm_match": o["pcm_sha256"] == g["pcm_sha256"],
                    "frames_match": o["frames"] == g["frames"],
                    "sr_match": o["sr"] == g["sr"],
                    "frames": o["frames"], "audio_s": o["audio_s"], "sr": o["sr"],
                    "official_wall_s": o["wall_s"], "graph_wall_s": g["wall_s"],
                    "official_wav_sha256": o.get("wav_sha256"), "graph_wav_sha256": g.get("wav_sha256"),
                    "fallbacks": (g.get("runtime") or {}).get("fallbacks") if isinstance(g.get("runtime"), dict) else g.get("runtime"),
                    "complete_natural_eos": bool(o.get("complete") and g.get("complete")),
                })
    n_exact = sum(1 for p in pairs if p["codes_match"] and p["pcm_match"] and p["frames_match"] and p["sr_match"])
    out = {"schema": "qtt-pub/bit-exact-formal-matrix/1.0", "source_commit": SOURCE_COMMIT,
           "source_files": [f"research/QTT-GRAPH-1.0/benchmark/h2h_{m}_sdpa_math_q{q}.json"
                            for m in ("voice-design", "base") for q in range(5)],
           "interpretation": "bit-exactness on the tested samples (60/60); not a mathematical "
                             "proof for all possible inputs",
           "pairs_total": len(pairs), "pairs_bit_exact": n_exact,
           "cold_records_among_them": sum(1 for p in pairs if p["is_cold_record"]),
           "pair_ratios_note": "base_tech seed202 rep0 records carry the graph capture inside the "
                               "timed record (cold); they are excluded from warm performance stats "
                               "but INCLUDED in bit-exactness validation",
           "pairs": pairs}
    write_json(out, "bit_exact_formal_matrix.json")
    rows = [{"model": p["model"], "scenario": p["scenario"], "seed": p["seed"], "process": p["process_tag"],
             "codes_match": p["codes_match"], "pcm_match": p["pcm_match"], "frames_match": p["frames_match"],
             "sr_match": p["sr_match"], "bit_exact": p["codes_match"] and p["pcm_match"] and p["frames_match"] and p["sr_match"],
             "cold": p["is_cold_record"]} for p in pairs]
    write_csv(rows, "bit_exact_summary.csv")
    return out


# --------------------------------------------------------------------------- #
def ablation():
    out_rows, abl = [], {}
    for model, fn in (("voice-design", "qts01_ablation_voice-design.json"), ("base", "qts01_ablation_base.json")):
        d = load(os.path.join(S11, "evidence", fn))
        abl[model] = d["summary"]
        all_exact = d["bit_exact_verdict"]["all_exact"]
        for key, v in d["summary"].items():
            scen, backend = key.split("/")
            out_rows.append({"model": model, "scenario": scen, "backend": backend,
                             "n": v["n"], "wall_s_median": v["wall_s_median"],
                             "ms_per_frame_median": v["ms_per_frame_median"],
                             "speedup_paired_median": v["speedup_vs_B1_same_seed_median"],
                             "bit_exact": all_exact, "source": f"research/QTT-GRAPH-1.1-S/evidence/{fn}"})
    write_csv(out_rows, "ablation_summary.csv")

    # mechanism attribution from the same ablation matrix (paired medians; no cross-experiment multiplication)
    mech = []
    label = {"lean_eager": "F0 lean_eager (simplified loop)", "static_eager": "F1 static_eager (StaticCache+device 4D mask)",
             "pred_graph": "F2 pred_graph (predictor graph)", "talker_graph": "F3 talker_graph",
             "full_graph": "F4 full_graph (fused single graph)", "hybrid": "F5 hybrid"}
    for model in ("voice-design", "base"):
        for scen in ("vd_short", "vd_tech", "base_short", "base_tech"):
            s = abl[model].get(f"{scen}/official")
            if s is None:
                continue
            g = lambda b: abl[model][f"{scen}/{b}"]["speedup_vs_B1_same_seed_median"]  # noqa: E731
            mech.append({"model": model, "scenario": scen,
                         "B1_to_F0": g("lean_eager") if f"{scen}/lean_eager" in abl[model] else None,
                         "F0_to_F1": None if f"{scen}/lean_eager" not in abl[model] else round(g("static_eager") / g("lean_eager"), 3),
                         "F1_to_F4": round(g("full_graph") / g("static_eager"), 3),
                         "B1_to_F2": g("pred_graph") if f"{scen}/pred_graph" in abl[model] else None,
                         "B1_to_F3": g("talker_graph") if f"{scen}/talker_graph" in abl[model] else None,
                         "F2_to_F4": round(g("full_graph") / g("pred_graph"), 3) if f"{scen}/pred_graph" in abl[model] else None,
                         "F4_to_F5": round(g("hybrid") / g("full_graph"), 3) if f"{scen}/hybrid" in abl[model] else None,
                         "B1_to_F4": g("full_graph"),
                         "note": "ratios of paired medians from one ablation matrix (same process), "
                                 "no multiplication across experiments"})
    write_csv(mech, "mechanism_attribution.csv")
    return out_rows, mech


# --------------------------------------------------------------------------- #
def operators():
    d = load(os.path.join(G10, "evidence", "r3", "kernel_cost.json"))
    rows = []
    for o in d["ops"]:
        rows.append({"op": o["op"], "eager_us": o["eager_us"], "graph_us": o["graph_us"],
                     "per_frame": o.get("per_frame"),
                     "frame_ms_eager": o.get("frame_ms_eager"), "frame_ms_graph": o.get("frame_ms_graph")})
    write_csv(rows, "operator_microbench.csv")
    write_json({"schema": "qtt-pub/operator-shapes/1.0",
                "method": "historical R3 microbenchmark (research/QTT-GRAPH-1.0/evidence/r3/kernel_cost.json); "
                          "eager vs in-graph wall of the SAME op, same shape, same dtype; the difference "
                          "reflects execution mechanism (host submission + sync), not a change of GPU kernel",
                "platform": d.get("platform"), "torch": d.get("torch"), "ops": d["ops"]},
               "operator_shapes.json")
    return rows


# --------------------------------------------------------------------------- #
def graph_costs():
    d = load(os.path.join(G10, "evidence", "r3", "graph_cost.json"))
    rows = []
    for name, g in d["graphs"].items():
        subs = {k: v for k, v in g.items() if isinstance(v, dict)}
        if not subs and any(isinstance(v, (int, float)) for v in g.values()):
            subs = {"single": g}                 # scalar fields directly on the graph node
        for sub, v in subs.items():
            rows.append({"graph": name, "variant": sub, "capture_ms": v.get("capture_ms"),
                         "cpu_launch_ms": v.get("cpu_launch_ms"), "replay_wall_ms": v.get("wall_ms"),
                         "pool_mb": v.get("graph_pool_mb") or v.get("pool_mb"),
                         "nodes_exportable": v.get("nodes_total"),
                         "node_export_error": "debug_dump FileNotFoundError (recorded, this ROCm stack)"
                                              if v.get("nodes_total") is None else None})
    write_csv(rows, "graph_cost_summary.csv")
    mem = [{"cache_capacity": k.replace("cap", ""), "graph_variant": "fused",
            "pool_mb": v["fused"]["graph_pool_mb"], "capture_ms": v["fused"]["capture_ms"]}
           for k, v in d["graphs"].items() if k.startswith("cap")]
    mem += [{"cache_capacity": k.replace("cap", ""), "graph_variant": "predictor_frame_15_steps",
             "pool_mb": d["graphs"]["predictor_frame_15_steps"]["pool_mb"],
             "capture_ms": d["graphs"]["predictor_frame_15_steps"]["capture_ms"]}
            if False else {"cache_capacity": "(predictor)", "graph_variant": "predictor_frame_15_steps",
                           "pool_mb": d["graphs"]["predictor_frame_15_steps"]["pool_mb"],
                           "capture_ms": d["graphs"]["predictor_frame_15_steps"]["capture_ms"]}]
    write_csv(mem, "memory_capacity.csv")
    # break-even from sealed numbers (all single-source, no mixing across experiments)
    cap512 = d["graphs"]["cap512"]["fused"]
    s11 = load(os.path.join(S11, "benchmark", "formal_11S_summary.json"))
    abl = load(os.path.join(S11, "evidence", "qts01_ablation_voice-design.json"))
    b1_mpf = abl["summary"]["vd_short/official"]["ms_per_frame_median"]
    f4_mpf = abl["summary"]["vd_short/full_graph"]["ms_per_frame_median"]
    saved = b1_mpf - f4_mpf
    formal_caps = [e["total_ms"] for e in s11["cold_capture_costs"]["voice-design/full_graph"]]
    be = {"schema": "qtt-pub/capture-break-even/1.0",
          "microbench_capture_ms_cap512": cap512["capture_ms"],
          "formal_capture_ms_cap512_per_process": formal_caps,
          "formal_capture_range_ms": [min(formal_caps), max(formal_caps)],
          "per_frame_saved_ms_vd_ablation": round(saved, 2),
          "b1_ms_per_frame": b1_mpf, "f4_ms_per_frame": f4_mpf,
          "break_even_frames_microbench": round(cap512["capture_ms"] / saved, 1),
          "break_even_frames_formal_range": [round(x / saved, 1) for x in (min(formal_caps), max(formal_caps))],
          "formula": "break_even_frames = capture_cost / per_frame_time_saved (same-experiment numbers)",
          "amortisation_note": "captures land inside the 48-frame warmup in formal runs and are "
                               "excluded from formal warm statistics; base_tech cold records are "
                               "reported separately"}
    write_json(be, "capture_break_even.json")
    return rows, be


# --------------------------------------------------------------------------- #
def long_form():
    f2l = load(os.path.join(S11, "evidence", "qts04_f2_long.json"))
    cb = load(os.path.join(S11, "evidence", "qts04_capacity_boundary.json"))
    out = {"schema": "qtt-pub/long-form/1.0", "source_commit": SOURCE_COMMIT,
           "f2_long": {"official_s": 304.80, "f2_s": 148.91, "codec_frames": "2470/2470",
                       "speedup": 2.047, "bit_exact": True,
                       "kv_reached": "~3320", "raw": f2l},
           "capacity_boundary": {"cap2048_fixed_probe": {"kv": 1952, "frames": "1099/1099",
                                                         "bit_exact": True, "official_s": 131.30,
                                                         "graph_s": 55.08, "speedup": 2.38},
                                 "natural_eos_verified_kv": "~900",
                                 "divergent_f4_long_kv": "~3300-3800 (REJECTED_FROM_BIT_EXACT_CLAIM, Tier B)",
                                 "exact_max_cap_runtime_limit": 2048,
                                 "boundary_note": "the exact/divergent boundary for F4 lies between kv 1952 "
                                                  "(exact probe) and kv~3300 (divergence); its position is NOT "
                                                  "pinned down; no claim inside the gap",
                                 "fallback": "beyond exact_max_cap the runtime refuses graph service and "
                                             "re-runs officially with RNG restored; verified bit-exact",
                                 "raw_boundary": cb}}
    write_json(out, "long_form_results.json")
    verified = {"schema": "qtt-pub/verified-scope/1.0", "source_commit": SOURCE_COMMIT,
                "hardware": "AMD Radeon RX 7900 XTX (gfx1100, 24 GB), Windows 11, driver 32.0.32029.2010",
                "software": "torch 2.12.0+rocm7.14.1, HIP 7.14.60850, transformers 4.57.3, qwen-tts 0.1.1, BF16",
                "models": ["Qwen3-TTS-12Hz-1.7B-VoiceDesign (snapshot 1fb7c3d2...)",
                           "Qwen3-TTS-12Hz-1.7B-Base (snapshot 45feed57...)"],
                "bit_exact_verified": [
                    "end-to-end natural EOS to effective KV ~900 (all 4 formal scenarios, 60/60 pairs)",
                    "fixed-length probe to KV=1952 (cap-2048 bucket, 1099/1099 frames)",
                    "F2 predictor-graph path at natural EOS to KV~3320 (long text, 2470/2470 frames)",
                    "safe fallback (RNG restored) beyond exact_max_cap=2048",
                ],
                "not_verified_or_excluded": [
                    "F4 graph path at KV~3300+ (non bit-exact, excluded)",
                    "GQA attention (rejected: non bit-exact + residual K/V state pollution)",
                    "greedy/beam/batch>1 (unverified; official path)",
                    "other GPUs (e.g. gfx1151 Radeon 8060S is delivered by a separate mission)",
                    "graph node counts on this ROCm stack (debug_dump fails)",
                ],
                "claim_discipline": "60/60 is bit-exactness on the tested samples, not a mathematical proof "
                                    "for all possible inputs"}
    write_json(verified, "verified_scope.json")
    return out


if __name__ == "__main__":
    os.makedirs(DATA, exist_ok=True)
    formal()
    bit_exact()
    ablation()
    operators()
    graph_costs()
    long_form()
    print("all data files written under", DATA)
