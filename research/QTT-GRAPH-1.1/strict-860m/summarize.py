"""Rebuild paired evidence from the original worker files. Does not need a GPU."""

import argparse
import csv
import json
import math
import statistics as stat
from collections import defaultdict
from pathlib import Path

import numpy as np
from campaign import BOTH, INITIAL_VD, PLAN, cases, digest, matrix, spoken, write_json

TESTS = list(PLAN["cases"])
Q_CASES = TESTS[:4]
IDENTITY = [
    "text_sha",
    "text_chars",
    "frames",
    "codes_sha",
    "new_sha",
    "codes_dtype",
    "codes_shape",
    "pcm_sha",
    "pcm_dtype",
    "pcm_shape",
    "sr",
    "tokens_sha",
    "tokens_shape",
    "tokens_dtype",
    "eos",
    "last",
    "cap",
    "gpu_rng",
    "cpu_rng",
]
PIN = ("python", "torch", "gpu", "arch", "attention", "sampling", "runtime", "packages", "source")


def require(condition, desc):
    if not condition:
        raise ValueError(desc)


def expected(key, model, records):
    if key.endswith(tuple(PLAN["tags"])):
        short, tech = cases(model)[:2]
        yield from (("warmup", short, 777, a) for a in BOTH)
        for i in range(3):
            for case in [short, tech]:
                for arm in BOTH:
                    yield ("formal", case, PLAN["cases"][case][2][i], arm)
        for r in records:
            if r["phase"] == "formal" and r["arm"] == "F4" and r["captures_ms"]:
                for arm in reversed(BOTH):
                    yield ("reverse", r["scenario"], r["seed"], arm)
    else:
        scenario, number, arm = key.split("-")
        for phase in ["cold", "repeat"]:
            yield (phase, scenario, int(number), arm)


def decoder_chunks(row):
    # qwen-tts 0.1.1 chunked_decode advances by 300. The ICL prefix is decoded
    # before trimming and the 25-frame left context does not advance the cursor.
    return math.ceil(row["codes_shape"][0] / 300)


def dispatch(row, *, original=False):
    if row["fallbacks"]:
        return False
    n = int(row["arm"] == "F4")
    return (
        row["frame_checks"] == n + row["grows"]
        and row["replays"] == n * row["frames"]
        and row["immediate_convs"] == 8 * n * (1 if original else decoder_chunks(row))
        and (n or not (row["captures_ms"] or row["grows"]))
    )


def read(root, partial=False):
    manifest = {}
    pin = None
    revisions = {}
    groups = defaultdict(dict)
    workers = {}
    for key, model in matrix():
        f = root / (key + ".json")
        if partial and not f.is_file():
            continue
        data = json.loads(f.read_bytes())
        if partial and not data["done"]:
            continue
        require(
            data["key"] == key
            and data["done"]
            and data["model"] == model
            and data["revision"] == PLAN["models"][model],
            key,
        )
        manifest[f.name] = digest(f.read_bytes())
        p = {k: data[k] for k in PIN}
        p["source"] = p["source"].copy()
        driver = p["source"].pop("campaign.py")
        group = "vd_isolated" if key.startswith("vd_") else "remaining"
        require(revisions.setdefault(group, driver) == driver, key + " worker revision drift")
        if len(set(revisions.values())) > 1:
            require(
                revisions
                == {
                    "vd_isolated": INITIAL_VD,
                    "remaining": "a76b0103202b5eaac10146be2c4bcd178014b66a52a2e36223e536157aa491ed",
                },
                key + " unexpected protocol revision",
            )
        pin = pin or p
        require(pin == p, key + " environment drift")
        require(
            p["arch"].startswith("gfx1152")
            and p["attention"]["math_enabled"]
            and not p["attention"]["mem_efficient_enabled"]
            and not p["attention"]["flash_enabled"],
            key + " stack",
        )
        require(data["profile"] == (None if key.endswith("-B1") else "860m-f4-v2"), key + " profile")
        rows = data["records"]
        seen = [(r["phase"], r["scenario"], r["seed"], r["arm"]) for r in rows]
        require(seen == list(expected(key, model, rows)), key + " sequence")
        for i, r in enumerate(rows):
            case = r["scenario"]
            text = spoken(PLAN["cases"][case][1])
            require(r["text_sha"] == digest(text.encode()) and r["text_chars"] == len(text), key + " script")
            require(r["cap"] == (48 if r["phase"] == "warmup" else PLAN["max_new_tokens"]), key + " cap")
            require(
                r["codes_shape"] == [data["reference_frames"] + r["frames"], 16]
                and r["sr"] == 24000
                and r["pcm_shape"] == [round(r["sr"] * r["audio_s"])]
                and r["pcm_dtype"] == "float32"
                and r["eos"] == 2150
                and 0 < r["decode_tail_s"] <= r["wall_s"],
                key + " shape",
            )
            if i == 0:
                parts = (
                    sum(data[k] for k in ["init_s", "load_s", "icl_s", "setup_s"])
                    + r["pre_api_s"]
                    + r["wall_s"]
                )
                require(abs(parts - r["launch_to_audio_s"]) < 1e-5, key + " timing")
            tag = key.split("-")[-1] if r["phase"] not in ("cold", "repeat") else "isolated"
            group = groups[r["phase"], case, tag, r["seed"]]
            require(r["arm"] not in group, key + " duplicate")
            group[r["arm"]] = r
        workers[key] = data
    return manifest, groups, workers


def pair_rows(groups, partial=False):
    pairs = []
    refs = {}
    unstable = []
    for (phase, case, tag, seed), g in groups.items():
        if partial and len(g) != 2:
            continue
        b, f = (g[k] for k in BOTH)
        problems = [k for k in IDENTITY if b[k] != f[k]]
        done = all(
            r["complete"]
            and r["last"] == r["eos"]
            and r["tokens_shape"] == [1, r["frames"] + 1]
            and 0 < r["frames"] < r["cap"] - 1
            for r in [b, f]
        )
        sentry = dispatch(b) and dispatch(f)
        original = dispatch(b, original=True) and dispatch(f, original=True)
        if phase != "warmup":
            old = refs.setdefault((case, seed), b)
            changed = [k for k in IDENTITY if b[k] != old[k]]
            if changed:
                unstable.append([case, seed, tag, phase, changed])
        captured = bool(f["captures_ms"])
        fallback = bool(f["fallbacks"] or b["fallbacks"])
        p = {
            "phase": phase,
            "scenario": case,
            "tag": tag,
            "seed": seed,
            "equal": not problems,
            "differences": "|".join(problems),
            "valid_original_8": done and original and not problems,
            "dispatch_original_8": original,
            "F4_chunks": decoder_chunks(f),
            "F4_convs": f["immediate_convs"],
            "complete": done,
            "dispatch": sentry,
            "fallback": fallback,
            "capture": captured,
            "capacities": "|".join(f["captures_ms"]),
            "grows": f["grows"],
            "admit": done and not fallback and not captured and phase != "warmup",
            "valid": done and sentry and not problems,
            "speed": b["wall_s"] / f["wall_s"],
            "cold_ratio": "",
        }
        if phase == "cold":
            p.update(cold_ratio=b["launch_to_audio_s"] / f["launch_to_audio_s"])
        for r in (b, f):
            for field in ("frames", "audio_s", "wall_s", "decode_tail_s", "rtf", "launch_to_audio_s"):
                p[r["arm"] + "_" + field] = r.get(field, "")
        pairs.append(p)
    return pairs, unstable


def bounds(values):
    return np.percentile(values, [2.5, 97.5]).tolist()


def cluster_by_tag(rows, rng):
    tags = sorted({p["tag"] for p in rows})
    if len(tags) < 2:
        return None
    groups = [np.array([p["speed"] for p in rows if p["tag"] == t]) for t in tags]
    picks = rng.choice(len(tags), (4000, len(tags)))
    return bounds([np.median(np.concatenate([groups[j] for j in sample])) for sample in picks])


def describe(rows, field="speed"):
    if not rows:
        return {"n": 0}
    ratios = [p[field] for p in rows]
    valid = [p[field] for p in rows if p["valid"]]
    result = {
        "n": len(rows),
        "median": stat.median(ratios),
        "geomean": stat.geometric_mean(ratios),
        "minimum": min(ratios),
        "maximum": max(ratios),
        "ge3": sum(x >= 3 for x in ratios),
        "bit_equal": sum(p["equal"] for p in rows),
        "valid": sum(p["valid"] for p in rows),
        "valid_ge3": sum(x >= 3 for x in valid),
        "valid_median": stat.median(valid) if valid else None,
        "captures": sum(p["capture"] for p in rows),
        "fallbacks": sum(p["fallback"] for p in rows),
    }
    for arm in BOTH:
        for col in ("audio_s", "wall_s", "decode_tail_s", "rtf", "launch_to_audio_s"):
            c = arm + "_" + col
            if all(p[c] != "" and p[c] is not None for p in rows):
                result[c] = stat.median(p[c] for p in rows)
    return result


def clustered_model(by_case):
    # Draw each process once per bootstrap slot and reuse its index for both texts.
    tags = PLAN["tags"]
    grouped = [[[p["speed"] for p in rows if p["tag"] == t] for t in tags] for rows in by_case]
    if any(not g for sub in grouped for g in sub):
        return None
    picks = np.random.default_rng(1).choice(len(tags), (4000, len(tags)))
    return bounds(
        [
            math.sqrt(math.prod(float(np.median([x for j in draw for x in sub[j]])) for sub in grouped))
            for draw in picks
        ]
    )


def panel(rows):
    rng = np.random.default_rng(0)
    crng = np.random.default_rng(1)
    table = {}
    for case in Q_CASES:
        sub = [p for p in rows if p["scenario"] == case]
        d = describe(sub)
        if sub:
            speeds = np.array([p["speed"] for p in sub])
            d["pairs_ci"] = bounds(np.median(rng.choice(speeds, (4000, len(sub))), axis=1))
            d["cluster_ci"] = cluster_by_tag(sub, crng)
            d["per_process"] = {
                t: describe([p for p in sub if p["tag"] == t]).get("median") for t in PLAN["tags"]
            }
            d["per_seed"] = {
                str(s): describe([p for p in sub if p["seed"] == s]).get("median")
                for s in PLAN["cases"][case][2]
            }
        table[case] = d
    for m in PLAN["models"]:
        short, tech = cases(m)[:2]
        sub = [[p for p in rows if p["scenario"] == c] for c in (short, tech)]
        d = describe(sub[0] + sub[1])
        if all(sub):
            d["gm_medians"] = math.sqrt(table[short]["median"] * table[tech]["median"])
            d["cluster_ci"] = clustered_model(sub)
        table[m] = d
    return table


def computation(manifest, groups, workers):
    pairs, unstable = pair_rows(groups)
    ref = {
        tuple(w[k] for k in ("reference_sha", "ref_codes_sha", "speaker_sha", "reference_frames"))
        for w in workers.values()
        if w["model"] == "Base"
    }
    prompt_ok = len(ref) == 1 and next(iter(ref))[0] == workers["vd_short-101-B1"]["reference_sha"]
    phases = {
        phase: [p for p in pairs if p["phase"] == phase]
        for phase in ["warmup", "cold", "repeat", "formal", "reverse"]
    }
    calls = [p for p in pairs if p["phase"] != "warmup"]
    official_ok = not unstable and prompt_ok
    gate = official_ok and all(p["valid"] for p in calls)
    warm = [p for p in phases["formal"] if p["admit"]]
    coverage = warm + [p for p in phases["reverse"] if p["admit"]]
    by_phase = {phase: describe(arr) for phase, arr in phases.items()}
    panels = {"qts05": panel(warm), "coverage": panel(coverage), "formal_all": panel(phases["formal"])}

    def meets(row):
        return bool(
            row.get("cluster_ci") and row["cluster_ci"][0] >= 3 and row.get("gm_medians", row["median"]) >= 3
        )

    stable = (
        gate
        and len(coverage) == 60
        and all(p["admit"] and p["speed"] >= 3 for p in phases["repeat"])
        and all(meets(row) for k in ["qts05", "coverage"] for row in panels[k].values())
    )
    timing = {}
    for arm in BOTH:
        for model in PLAN["models"]:
            sub = [w for k, w in workers.items() if k.endswith(arm) and w["model"] == model]
            timing[model + "_" + arm] = {
                k: stat.median(w[k] for w in sub) for k in ["init_s", "load_s", "icl_s", "setup_s"]
            }
    out = dict(
        manifest=manifest,
        phase_totals=by_phase,
        isolated_startup=timing,
        cross_process_B1_changes=unstable,
        prompt_identical=prompt_ok,
        lossless_gate=gate,
        stable_3x=stable,
        every_hot_pair_3x=stable and all(p["speed"] >= 3 for p in coverage),
        non_warmup=describe(calls),
        **panels,
    )
    for name, phase, field in [
        ("cold_e2e", "cold", "cold_ratio"),
        ("cold_api", "cold", "speed"),
        ("repeat", "repeat", "speed"),
    ]:
        out[name] = {s: describe([p for p in phases[phase] if p["scenario"] == s], field) for s in TESTS}
    out["excluded_formal"] = [
        (p["scenario"], p["tag"], p["seed"], p["capture"], p["fallback"], p["complete"])
        for p in phases["formal"]
        if not p["admit"]
    ]
    out["failures"] = [
        (p["phase"], p["scenario"], p["tag"], p["seed"], p["differences"], p["complete"], p["dispatch"])
        for p in calls
        if not p["valid"]
    ]
    out["hot_totals"] = {"qts05": describe(warm), "coverage": describe(coverage)}
    out["decoder_check"] = {}
    for name, arr in {**phases, "qts05": warm, "coverage": coverage, "nonwarmup": calls}.items():
        out["decoder_check"][name] = {}
        for model in PLAN["models"]:
            subset = [p for p in arr if p["scenario"] in cases(model)]
            out["decoder_check"][name][model] = {
                "n": len(subset),
                "dispatch_original_8": sum(p["dispatch_original_8"] for p in subset),
                "dispatch_per_chunk": sum(p["dispatch"] for p in subset),
                "valid_original_8": sum(p["valid_original_8"] for p in subset),
                "valid_per_chunk": sum(p["valid"] for p in subset),
            }
    out["isolated_by_model"] = {}
    for model in PLAN["models"]:
        isolated = {}
        for label, phase, field in [
            ("cold_e2e", "cold", "cold_ratio"),
            ("cold_api", "cold", "speed"),
            ("repeat", "repeat", "speed"),
        ]:
            subset = [p for p in phases[phase] if p["scenario"] in cases(model)]
            isolated[label] = describe(subset, field)
        out["isolated_by_model"][model] = isolated
    return out, pairs


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("raw", type=Path)
    cli.add_argument("--out", type=Path)
    cli.add_argument("--progress", action="store_true")
    a = cli.parse_args()
    obs = read(a.raw, a.progress)
    if a.progress:
        pairs, unstable = pair_rows(obs[1], True)
        print("done", len(obs[0]), "B1 changed", len(unstable))
        for p in pairs[-6:]:
            print(
                p["phase"],
                p["scenario"],
                p["tag"],
                p["seed"],
                round(p["speed"], 3),
                round(p["cold_ratio"] or 0, 3),
                p["valid"],
                p["capacities"],
                p["differences"],
            )
        return
    out, pairs = computation(*obs)
    dest = a.out or a.raw.parent
    dest.mkdir(exist_ok=True, parents=True)
    write_json(dest / "summary.json", out)
    with (dest / "pairs.csv").open("w", newline="", encoding="utf8") as stream:
        w = csv.DictWriter(stream, fieldnames=list(pairs[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(pairs)
    print("lossless", out["lossless_gate"], "stable", out["stable_3x"], out["phase_totals"]["formal"])


if __name__ == "__main__":
    main()
