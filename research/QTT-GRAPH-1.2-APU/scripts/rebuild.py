"""Offline summary from git-tracked JSON; Python 3.11+, NumPy."""

import csv
import hashlib
import json
import statistics as stats
from collections import defaultdict
from pathlib import Path

import numpy as np

A = Path(__file__).resolve().parents[1]
B = A / "benchmark"
median = stats.median
SCENES = {"vd_short": 101, "vd_tech": 102, "base_short": 201, "base_tech": 202}
MATCH = ("input_sha256", "tokens", "decoder_input", "pcm", "frames", "sr", "last", "kv", "cap", "l0")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p):
    return json.loads(p.read_bytes())


def write(p, x):
    p.write_text(
        json.dumps(x, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def table(p, rows):
    with p.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def percentile(values, q):
    v = sorted(values)
    pos = q * (len(v) - 1)
    i = int(pos)
    return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (pos - i)


def ci95(groups, seed):
    if len(groups) < 2:
        return None
    rng = np.random.default_rng(seed)
    draws = [
        median(x for i in rng.choice(len(groups), len(groups), replace=True) for x in groups[i])
        for _ in range(4000)
    ]
    return [percentile(draws, q) for q in (0.025, 0.975)]


def same(x, y):
    return (
        all(x[k] == y[k] for k in MATCH)
        and x["last"] == 2150
        and x["natural"]
        and y["natural"]
        and 0 < x["frames"] < x["cap"]
        and x["tokens"]["shape"] == [x["frames"], 16]
        and len(x["pcm"]["shape"]) == 1
        and x["pcm"]["shape"][0] > 0
        and x["sr"] == 24000
    )


def ablation():
    rows = []
    for doc in read(B / "ablation_raw.json"):
        records = doc["records"]
        for r in records:
            if r["role"] != "ABLATION":
                continue
            b = r["backend"]
            ref = next(
                x
                for x in records
                if x["backend"] == "B1"
                and x["scenario"] == r["scenario"]
                and x["role"] == "ABLATION"
                and x["seed"] == r["seed"]
            )
            rt = r["runtime"]
            captures = rt.get("captured_this_run_ms", {})
            cold = next(x for x in records if x["role"] == "SMOKE" and x["backend"] == b)
            ok = same(ref, r)
            reps = rt.get("replays", 0)
            fb = len(rt.get("fallbacks", []))
            valid = (
                ok and not fb and (reps == r["frames"] if b in ("F2", "F3", "F4", "F5") else not reps)
            )
            if b == "F1":
                valid &= rt["eager_frames"] == r["frames"] and not captures
            row = {
                k: r[k]
                for k in (
                    "scenario",
                    "backend",
                    "seed",
                    "wall_s",
                    "audio_s",
                    "frames",
                    "ms_frame",
                    "realtime",
                    "allocated_MiB",
                    "reserved_MiB",
                    "process_pool_MiB",
                )
            }
            rows.append(
                dict(
                    **row,
                    capture_ms=sum(captures.values()),
                    cold="yes" if captures else "no",
                    prime_capture_ms=sum(cold["runtime"].get("captured_this_run_ms", {}).values()),
                    replays=reps,
                    fallbacks=fb,
                    exact=ok,
                    speedup=ref["wall_s"] / r["wall_s"] if valid else None,
                )
            )
    write(B / "ablation_summary.json", rows)
    table(B / "ablation_summary.csv", rows)


def formal(group="formal"):
    records = defaultdict(list)
    inputs = {}
    ids = set()
    docs = []
    signatures = {}
    for file in sorted((B / (group + "_raw")).glob(group + "-*.json")):
        d = read(file)
        assert file.stem == d["tag"] and d["tag"] not in ids
        ids.add(d["tag"])
        assert d["done"] and not d["status"]
        docs.append(
            {
                "tag": d["tag"],
                "commit": d["commit"],
                "utc": d["utc"],
                "pid": d["pid"],
                "load_s": d["load_s"],
                "ref_s": d.get("reference_encode_s"),
                "sha256": sha(file),
            }
        )
        sig = [
            d.get(k) for k in ("torch", "hip", "sources", "generation", "weights", "reference", "attn")
        ]
        assert signatures.setdefault(d["model"], sig) == sig
        assert d["attn"] == "sdpa" and d["generation"]["do_sample"]
        pairs = defaultdict(list)
        for r in d["records"]:
            if r["role"] == "FORMAL_BENCHMARK":
                pairs[r["scenario"], r["seed"]].append(r)
        assert len(pairs) == 6
        for (s, seed), pair in pairs.items():
            assert 0 <= seed - SCENES[s] < 3 and len(pair) == 2
            assert s.startswith("vd" if d["model"] == "voice-design" else "base")
            x, y = sorted(pair, key=lambda r: r["backend"])
            assert x["backend"] == "B1" and y["backend"] == ("F2" if group == "formal" else "F4")
            assert inputs.setdefault((s, seed), x["input_sha256"]) == x["input_sha256"]
            rt = y["runtime"]
            ok = same(x, y)
            assert x["cap"] == d["generation"]["max_new_tokens"]
            valid = ok and not rt["fallbacks"] and rt["replays"] == y["frames"]
            cold = bool(rt["captured_this_run_ms"])
            records[s].append(
                {
                    "tag": d["tag"],
                    "seed": seed,
                    "first": pair[0]["backend"],
                    "exact": ok,
                    "cold": cold,
                    "admitted": valid and not cold,
                    "graph": y["backend"],
                    "B1": x["wall_s"],
                    "G": y["wall_s"],
                    "speedup": x["wall_s"] / y["wall_s"],
                    "realtime": y["audio_s"] / y["wall_s"],
                    "official_rt": x["audio_s"] / x["wall_s"],
                    "allocated_MiB": y["allocated_MiB"],
                    "pool_MiB": y["process_pool_MiB"],
                    "frames": y["frames"],
                    "kv": y["kv"],
                }
            )
    result = {}
    for s, allrows in records.items():
        rows = [r for r in allrows if r["admitted"]]
        groups = defaultdict(list)
        for r in rows:
            groups[r["tag"]].append(r["speedup"])
        assert len({r["graph"] for r in allrows}) == 1
        out = {
            "scenario": s,
            "backend": allrows[0]["graph"],
            "n": len(allrows),
            "warm": len(rows),
            "exact": sum(r["exact"] for r in allrows),
            "cold": sum(r["cold"] for r in allrows),
        }
        if rows:
            for k in ("B1", "G", "speedup", "realtime", "official_rt", "allocated_MiB", "pool_MiB"):
                out[k] = median(r[k] for r in rows)
                out[k + "_p95"] = percentile([r[k] for r in rows], 0.95)
            out["ratio_medians"] = out["B1"] / out["G"]
            out["cluster_CI95"] = ci95(list(groups.values()), 1)
            out["pair_CI95"] = ci95([[r["speedup"]] for r in rows], 0)
            out["process_medians"] = {k: median(v) for k, v in groups.items()}
        result[s] = out
    gm = (
        stats.geometric_mean(result[s]["speedup"] for s in ("vd_short", "vd_tech"))
        if all(result.get(s, {}).get("warm") for s in ("vd_short", "vd_tech"))
        else None
    )
    write(B / (group + "_summary.json"), {"scenes": result, "vd_geomean": gm})
    write(B / (group + "_manifest.json"), {"processes": docs, "pairs": records})
    if result:
        table(B / (group + "_summary.csv"), list(result.values()))


def controls():
    """Separate natural-EOS comparisons. Never pool these with formal pairs."""
    for suffix, order, role in [
        ("static", ("B1", "F0", "F1"), "CACHE_CONTROL"),
        ("matched", ("B1", "F1", "F2", "F4"), "MATCHED_ABLATION"),
    ]:
        rows = []
        for scene, seed in SCENES.items():
            doc = read(A / "evidence" / (scene.split("_")[0] + suffix + ".json"))
            assert doc["done"] and not doc["status"]
            recs = [
                r
                for r in doc["records"]
                if r["scenario"] == scene
                and r["seed"] == seed
                and (r["role"] == role or (suffix == "static" and r["role"] == "WARMUP"))
            ]
            arms = {r["backend"]: r for r in recs}
            assert len(recs) == len(order) and set(arms) == set(order)
            for key, r in arms.items():
                rt = r["runtime"]
                assert (
                    same(arms["B1"], r)
                    and not rt.get("fallbacks")
                    and not rt.get("captured_this_run_ms")
                )
                assert rt.get("replays", 0) == (r["frames"] if key in ("F2", "F4") else 0)
                if key == "F1":
                    assert rt["eager_frames"] == r["frames"]
                if key == "F0":
                    assert rt["lean_frames"] == r["frames"]
            times = {key: arms[key]["wall_s"] for key in order}
            row = {"scene": scene, **{key + "_s": round(t, 3) for key, t in times.items()}}
            contrasts = (
                [("F0", "F1")]
                if suffix == "static"
                else [("B1", "F1"), ("F1", "F4"), ("F2", "F4"), ("B1", "F4")]
            )
            for x, y in contrasts:
                row[x + "_" + y] = round(times[x] / times[y], 3)
            rows.append(row)
        table(B / (suffix + ".csv"), rows)


if __name__ == "__main__":
    controls()
    ablation()
    formal()
    formal("narrow")
