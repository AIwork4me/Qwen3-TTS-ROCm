"""Independent reconstruction from worker JSON, without the campaign or summary modules.

Compare derived totals only after computing them. Never use a modal output to replace
an unmatched control. Structural failures and scientifically negative results differ.
"""

import argparse
import hashlib
import json
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ARMS = ("B1", "F4")
MODELS = {"VoiceDesign": "vd", "Base": "base"}
KEYS = [
    "codes_sha",
    "new_sha",
    "pcm_sha",
    "tokens_sha",
    "gpu_rng",
    "cpu_rng",
    "sr",
    "frames",
    "last",
    "eos",
    "codes_dtype",
    "pcm_dtype",
    "tokens_dtype",
    "codes_shape",
    "pcm_shape",
    "tokens_shape",
]
CAP = 2048


def check(condition, name):
    if not condition:
        raise ValueError(name)


def identity(r):
    return tuple(str(r[k]) for k in KEYS)


def collect(directory, plan):
    raw = {}
    groups = defaultdict(dict)
    icl = set()
    for model, prefix in MODELS.items():
        fixed = [prefix + "_short", prefix + "_tech"]
        for suffix in ["short", "tech", "micro"]:
            name = prefix + "_" + suffix
            kind, _, seeds = plan["cases"][name]
            check(kind == model and len(set(seeds)) == 3, name)
            for seed in seeds:
                for arm in ARMS:
                    raw[f"{name}-{seed}-{arm}"] = (
                        model,
                        [(ph, name, seed, arm) for ph in ["cold", "repeat"]],
                    )
        for i in range(5):
            order = [("warmup", fixed[0], 777, a) for a in ARMS]
            order.extend(
                ("formal", k, plan["cases"][k][2][j], a) for j in range(3) for k in fixed for a in ARMS
            )
            raw[f"{model}-q{i}"] = (model, order)
    check(len(raw) == 46 and {p.stem for p in directory.glob("*.json")} == set(raw), "worker set")
    hashes = {}
    for key, (model, order) in raw.items():
        path = directory / (key + ".json")
        blob = path.read_bytes()
        hashes[path.name] = hashlib.sha256(blob).hexdigest()
        data = json.loads(blob)
        check(
            data["key"] == key
            and data["model"] == model
            and data["done"]
            and data["revision"] == plan["models"][model],
            key,
        )
        if key == "vd_short-101-B1":
            source = data["reference_sha"]
        if model == "Base":
            icl.add(
                tuple(data[k] for k in ("reference_sha", "speaker_sha", "ref_codes_sha", "reference_frames"))
            )
        rows = data["records"]
        for r in rows:
            if r["phase"] == "formal" and r["arm"] == "F4" and r["captures_ms"]:
                order.extend(("reverse", r["scenario"], r["seed"], a) for a in ["F4", "B1"])
        for r, expected in zip(rows, order, strict=True):
            phase, name, seed, arm = expected
            check(tuple(r[k] for k in ["phase", "scenario", "seed", "arm"]) == expected, key)
            if phase == "warmup":
                check(r["cap"] == 48, key)
                continue
            tag = "isolated" if phase in {"cold", "repeat"} else key[-2:]
            subject = (phase, name, seed, tag)
            check(arm not in groups[subject], subject)
            groups[subject][arm] = r
            check(
                r["sr"] == 24000
                and r["codes_shape"] == [r["frames"] + data["reference_frames"], 16]
                and r["cap"] == CAP
                and r["eos"] == 2150
                and math.isclose(r["rtf"] * r["audio_s"], r["wall_s"]),
                subject,
            )
    return groups, hashes, len(icl) == 1 and next(iter(icl))[0] == source


def measure(groups):
    identities = defaultdict(lambda: {a: Counter() for a in ARMS})
    texts = defaultdict(set)
    pairs = []
    for (phase, case, seed, tag), data in groups.items():
        b, f = (data[a] for a in ARMS)
        for a, r in data.items():
            identities[case, seed][a][identity(r)] += 1
            texts[case].add(r["text_sha"])
        complete = all(
            r["complete"]
            and r["last"] == 2150
            and 0 < r["frames"] < CAP - 1
            and r["tokens_shape"] == [1, r["frames"] + 1]
            for r in data.values()
        )
        fallback = any(r["fallbacks"] for r in data.values())
        dispatched = (
            not fallback
            and all(b[k] == 0 for k in ("replays", "immediate_convs", "grows", "frame_checks"))
            and not b["captures_ms"]
            and f["replays"] == f["frames"]
            and f["frame_checks"] == 1 + f["grows"]
            and f["immediate_convs"] == 8 * len(range(0, f["codes_shape"][0], 300))
        )
        exact = identity(b) == identity(f)
        admitted = complete and not fallback and not f["captures_ms"]
        pairs.append(
            {
                "phase": phase,
                "case": case,
                "seed": seed,
                "tag": tag,
                "raw": data,
                "exact": exact,
                "fallback": fallback,
                "complete": complete,
                "dispatch": dispatched,
                "valid": complete and exact and dispatched,
                "admit": admitted,
                "speed": b["wall_s"] / f["wall_s"],
            }
        )
    check(len(identities) == 18 and all(len(v) == 1 for v in texts.values()), "text or seed set")
    return pairs, identities


def diagnose(rows, identities):
    mismatches = []
    for p in rows:
        if p["valid"]:
            continue
        b, f = (p["raw"][a] for a in ARMS)
        reps = identities[p["case"], p["seed"]]
        mismatches.append(
            {
                "id": [p[k] for k in ("phase", "case", "seed", "tag")],
                "different_fields": [k for k in KEYS if b[k] != f[k]],
                "complete": p["complete"],
                "dispatch": p["dispatch"],
                "fallback": p["fallback"],
                "new_frames": [b["frames"], f["frames"]],
                "new_caps": list(f["captures_ms"]),
                "grows": f["grows"],
                "observations_per_arm": sum(reps["B1"].values()),
                "B1_signature_counts_in_B1_F4": [reps[a][identity(b)] for a in ARMS],
                "F4_signature_counts_in_B1_F4": [reps[a][identity(f)] for a in ARMS],
            }
        )
    return mismatches


def totals(rows, clock="wall_s"):
    if not rows:
        return {"n": 0}

    def ratios(metric):
        return [metric(p["raw"]["B1"]) / metric(p["raw"]["F4"]) for p in rows]

    speeds = ratios(lambda r: r[clock])
    return {
        "n": len(rows),
        "median": st.median(speeds),
        "valid": sum(p["valid"] for p in rows),
        "identical": sum(p["exact"] for p in rows),
        "valid_ge3": sum(p["valid"] and x >= 3 for p, x in zip(rows, speeds, strict=True)),
        "fallbacks": sum(p["fallback"] for p in rows),
        "not_complete": sum(not p["complete"] for p in rows),
        "recorded_F4_replays": sum(p["raw"]["F4"]["replays"] for p in rows),
        "F4_new_frames": sum(p["raw"]["F4"]["frames"] for p in rows),
        "tail_s_median": {a: st.median(p["raw"][a]["decode_tail_s"] for p in rows) for a in ARMS},
        "pre_decode_ratio_median": st.median(ratios(lambda r: r["wall_s"] - r["decode_tail_s"])),
    }


def reconstruct(directory):
    plan = json.loads(Path(__file__).with_name("plan.json").read_bytes())
    groups, hashes, prompt_ok = collect(directory, plan)
    rows, identities = measure(groups)
    proof = {
        "hashes": hashes,
        "prompt_identical": prompt_ok,
        "non_warmup": totals(rows),
        "exceptions": diagnose(rows, identities),
    }
    for model, prefix in MODELS.items():
        sub = [p for p in rows if p["case"].startswith(prefix + "_")]
        by_phase = {
            ph: [p for p in sub if p["phase"] == ph] for ph in ["cold", "repeat", "formal", "reverse"]
        }
        warm = [p for p in by_phase["formal"] if p["admit"]]
        all_warm = warm + [p for p in by_phase["reverse"] if p["admit"]]
        check(len({(p["case"], p["seed"], p["tag"]) for p in all_warm}) == len(all_warm), model)
        report = {ph: totals(v) for ph, v in by_phase.items()}
        report["cold_e2e"] = totals(by_phase["cold"], "launch_to_audio_s")
        report["all"] = totals(sub)
        report["variants_by_arm"] = {
            a: {
                f"{k}/{n}": len(reps[a])
                for (k, n), reps in identities.items()
                if k.startswith(prefix + "_") and len(reps[a]) > 1
            }
            for a in ARMS
        }
        for label, pairs in [("formal_all", by_phase["formal"]), ("qts05", warm), ("coverage", all_warm)]:
            panel = totals(pairs)
            medians = []
            per_tag = []
            for case in (prefix + "_short", prefix + "_tech"):
                buckets = [
                    [p["speed"] for p in pairs if p["case"] == case and p["tag"] == f"q{i}"] for i in range(5)
                ]
                per_tag.append(buckets)
                flat = [v for bucket in buckets for v in bucket]
                if flat:
                    medians.append(st.median(flat))
            if len(medians) == 2:
                panel["gm_medians"] = st.geometric_mean(medians)
                if all(bucket for buckets in per_tag for bucket in buckets):
                    # Same cluster indices across both scenarios. Independent implementation.
                    rng = np.random.default_rng(1)
                    draws = rng.integers(0, 5, size=(4000, 5))
                    samples = [
                        math.sqrt(
                            math.prod(st.median(v for i in idx for v in buckets[i]) for buckets in per_tag)
                        )
                        for idx in draws
                    ]
                    panel["cluster_ci"] = np.quantile(samples, [0.025, 0.975]).tolist()
            report[label] = panel
        proof[model] = report
    return proof


def compare(proof, summary):
    check(proof["hashes"] == summary["manifest"], "manifest")
    check(proof["prompt_identical"] == summary["prompt_identical"], "reference")
    check(
        [v["id"] for v in proof["exceptions"]] == [[a, b, d, c] for a, b, c, d, *_ in summary["failures"]],
        "failures",
    )
    for model in MODELS:
        for key in ("formal_all", "qts05", "coverage", "cold_e2e", "cold_api", "repeat"):
            a = proof[model]["cold" if key == "cold_api" else key]
            if key in ("cold_e2e", "cold_api", "repeat"):
                b = summary["isolated_by_model"][model][key]
            else:
                b = summary[key][model]
            for metric in ("n", "median", "valid", "valid_ge3", "gm_medians", "cluster_ci"):
                if a.get(metric) is not None or b.get(metric) is not None:
                    check(np.allclose(a[metric], b[metric], rtol=0, atol=1e-12), (model, key, metric))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("raw", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    proof = reconstruct(args.raw)
    if args.summary:
        compare(proof, json.loads(args.summary.read_bytes()))
    args.out.write_text(json.dumps(proof, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print("Reconstructed", proof["non_warmup"]["n"], "pairs, exceptions", len(proof["exceptions"]))
