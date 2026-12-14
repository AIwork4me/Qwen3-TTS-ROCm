"""Prepare evidence-linked scene data. All paths are relative to the APU study."""

import csv

from rebuild import A, B, read, same, table, write

U = A / "education"
D = U / "data"
E = A / "evidence"
fields = {}


def add(key, file, scope, unit, value, kind="measured", gpu="gfx1151"):
    assert (A / file).exists()
    fields[key] = {
        "evidence_id": f"APU-{len(fields) + 1:02d}",
        "source_file": file,
        "measurement_scope": scope,
        "unit": unit,
        "platform": gpu,
        "measured_or_illustrative": kind,
        "value": value,
    }


s = "vd_short, seed 101, BF16"
profile = read(E / "profB1.json")
frame = read(D / "proof.json")["B1"]
core = "../QTT-GRAPH-1.0/qtt/core.py"
add(
    "model_structure",
    "evidence/model_structure.json",
    "F01 local model configs",
    "layers + groups",
    read(E / "model_structure.json"),
)
add(
    "codec_frame_structure",
    "education/data/proof.json",
    s,
    "samples, Hz, milliseconds",
    {
        "samples": frame["pcm"]["shape"][0] // frame["frames"],
        "rate": frame["sr"],
        "duration_ms": frame["pcm"]["shape"][0] * 1000 / frame["frames"] / frame["sr"],
        "groups": frame["tokens"]["shape"][1],
    },
)
add(
    "official_execution_steps",
    "evidence/profB1.json",
    s,
    "ordered stages",
    [
        "prompt prefill",
        "draw code 0",
        "predict codes 1–15",
        "talker step and cache update",
        "repeat through EOS",
        "speech tokenizer decode",
    ],
    "illustrative",
)
spans = list(csv.DictReader((D / "trace_spans.csv").open()))
add(
    "predictor_steps",
    "education/data/trace_spans.csv",
    s + ", profiled frame 3",
    "ms",
    [
        {"group": i + 1, "start_ms": float(r["start_ms"]), "duration_ms": float(r["duration_ms"])}
        for i, r in enumerate(
            x for x in spans if x["label"] == "APU/pred_step" and x["backend"] == "B1"
        )
    ],
)
add(
    "talker_steps",
    "evidence/profB1.json",
    s + ", first 16 frames incl nested predictor",
    "ms",
    [r for r in profile["events"] if r["label"] in ("prefill", "talker_frame")],
)
add(
    "graph_capture_steps",
    core,
    "capture_graph",
    "ordered stages",
    ["fork_rng", "side stream warmup", "reset", "capture static addresses", "restore RNG"],
    "illustrative",
)
add(
    "graph_replay_steps",
    core,
    "PredictorRunner / GraphRuntime._loop",
    "ordered stages",
    {
        "F2": ["copy predictor input", "replay 15 steps", "official dynamic-cache talker"],
        "F4": [
            "update token and position",
            "replay predictor + static talker",
            "draw next token outside graph",
        ],
    },
    "illustrative",
)
add(
    "ablation_results",
    "benchmark/ablation_summary.json",
    "One paired trial per scene against B1 MATH. Stock F4 failed all four. Keep failed timings separate.",
    "s, ms/frame, MiB, counts and ratios",
    read(B / "ablation_summary.json"),
)
for key, prefix in (("benchmark_results", "formal"), ("width_aware_F4", "narrow")):
    add(
        key,
        f"benchmark/{prefix}_summary.json",
        "Official B1 SDPA MATH within this round only. Independent rounds do not rank F2 vs F4. Sample-specific.",
        "s, MiB, frames, ratios and CI95",
        read(B / (prefix + "_summary.json")),
    )
add(
    "bit_exact_comparison",
    "education/data/proof.json",
    s + ", stock F4 negative control",
    "bytes SHA256, counts, native errors",
    read(D / "proof.json"),
)
cross = list(csv.DictReader((D / "cross.csv").open()))
for x in cross:
    for k in ("B1", "G", "speedup", "realtime", "n", "allocated_MiB"):
        x[k] = float(x[k])
    x["exact"] = x["exact"] == "True"
add(
    "cross_gpu_results",
    "education/data/cross.csv",
    "Within-device MATH, warm medians. Different hardware, software and Base reference. APU uses width-aware F4.",
    "s, ratios and pairs",
    cross,
    gpu="gfx1151 + gfx1100",
)
x, y = read(E / "vdlong.json")["records"]
add(
    "long_form_strategy",
    "evidence/vdlong.json",
    "VoiceDesign seed 104 single pair vs B1 MATH, includes cold capture",
    "s, frames, tokens, ratio",
    {
        "B1": x["wall_s"],
        "F2": y["wall_s"],
        "frames": x["frames"],
        "audio_s": x["audio_s"],
        "kv": x["kv"],
        "configured_max": x["cap"],
        "speedup": x["wall_s"] / y["wall_s"],
        "exact": same(x, y),
    },
)
cold = []
for group in ("formal", "narrow"):
    for path in sorted((B / (group + "_raw")).glob("*.json")):
        doc = read(path)
        for r in doc["records"]:
            if r["role"] in ("COLD_REQUEST", "WARMUP", "FORMAL_BENCHMARK") and r["backend"] != "B1":
                cold.append(
                    {
                        "id": r["id"],
                        "model": doc["model"],
                        "arm": r["backend"],
                        "role": r["role"],
                        "seconds": r["wall_s"],
                        "capture_ms": sum(r["runtime"]["captured_this_run_ms"].values()),
                        "frames": r["frames"],
                        "pool_MiB": r["process_pool_MiB"],
                    }
                )
table(D / "cold_warm.csv", cold)
add(
    "cold_warm_comparison",
    "education/data/cold_warm.csv",
    "model resident; seed 777 primes, separate formal seeds",
    "s, ms, frames, MiB",
    cold,
)
add(
    "capture_break_even",
    "education/data/capture_model.csv",
    "F2 illustrative, N × ablated saving/frame − capture",
    "frames, ms",
    [{k: float(v) for k, v in row.items()} for row in csv.DictReader((D / "capture_model.csv").open())],
    "illustrative",
)
add(
    "trace_spans",
    "education/data/trace_spans.csv",
    "Host frame 3. B1 spans the frame forward. Stock F4 spans replay only. No event reduction percentage.",
    "ms",
    [
        {
            "backend": r["backend"],
            "label": r["label"],
            "start_ms": float(r["start_ms"]),
            "duration_ms": float(r["duration_ms"]),
        }
        for r in spans
    ],
)
for label, control, scope in [
    ("static_path_control", "static", "F0 vs width-aware F1, one pair. B1 is a warmup reference"),
    ("matched_graph_control", "matched", "B1, width-aware F1, F2 and width-aware F4, one per scene"),
]:
    with (B / (control + ".csv")).open() as f:
        values = [
            {k: v if k == "scene" else float(v) for k, v in row.items()} for row in csv.DictReader(f)
        ]
    add(label, "benchmark/" + control + ".csv", scope, "seconds, ratios", values)
add(
    "claim_scope",
    "APU_FINAL_REVIEW.md",
    "Interpretation limits for every scene",
    "text",
    {
        "baseline": "Official B1 SDPA MATH. Default B0 Flash/Efficient runs with different outputs.",
        "width": "KV=269 identifies width sensitivity in the tested shapes only. The 60 exact pairs do not prove all inputs.",
        "comparison": "Use matched_graph_control for a single supplementary comparison per scene. Do not rank using the two independent formal rounds.",
        "auto": "gfx1151 stays official unless the research path is explicitly selected.",
        "profile": "F4's two ATen events span replay only. B1's 29880 span frame forward. No comparable percentage.",
    },
    "illustrative",
)
add(
    "voice_design_geomeans",
    "CROSS_ARCHITECTURE_REPORT.md",
    "Geometric mean of Short and Technical median paired speedups. Separate B1 MATH controls.",
    "ratio",
    {
        "gfx1100_F4": 2.9536,
        "gfx1151_F2": round(read(B / "formal_summary.json")["vd_geomean"], 4),
        "gfx1151_width_aware_F4": round(read(B / "narrow_summary.json")["vd_geomean"], 4),
    },
    gpu="gfx1151 + gfx1100",
)
write(U / "animation_data.json", fields)
