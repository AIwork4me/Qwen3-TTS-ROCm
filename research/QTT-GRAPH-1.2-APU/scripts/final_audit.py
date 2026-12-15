"""Independently recompute from worker JSON only. No imports from the benchmark code."""

import hashlib
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEEDS = {"vd_short": 101, "vd_tech": 102, "base_short": 201, "base_tech": 202}
FIELDS = (
    "input_sha256",
    "tokens",
    "pcm",
    "decoder_input",
    "frames",
    "sr",
    "last",
    "cap",
    "l0",
    "kv",
    "audio_s",
)


def verify(ref, graph, warm=True):
    assert ref["backend"] == "B1" and not ref["runtime"]
    assert all(ref[k] == graph[k] for k in FIELDS)
    for r in (ref, graph):
        assert r["natural"] is True and r["last"] == 2150
        assert r["sr"] == 24000 and r["tokens"]["dtype"] == "int64" and r["pcm"]["dtype"] == "float32"
        assert r["tokens"]["shape"] == [r["frames"], 16] and r["frames"] == r["kv"] - r["l0"]
        assert 0 < r["frames"] < r["cap"] and r["pcm"]["shape"] == [round(r["audio_s"] * r["sr"])]
        assert math.isfinite(r["wall_s"]) and r["wall_s"] > 0
    rt = graph["runtime"]
    assert rt["replays"] == rt["graph_frames"] == graph["frames"]
    assert not (rt["eager_frames"] or rt["lean_frames"] or rt["fallbacks"])
    if warm:
        assert not rt["captured_this_run_ms"]


def interval(samples, seed):
    # Draw process indices or pair indices, never separate numerator and denominator.
    indexes = np.random.default_rng(seed).integers(len(samples), size=(4000, len(samples)))
    draws = np.median(samples[indexes].reshape(4000, -1), axis=1)
    return np.quantile(draws, [0.025, 0.975]).tolist()


def audit():
    out = {}
    baselines = {}
    seen = set()
    ids = set()
    for prefix, backend in (("formal", "F2"), ("narrow", "F4")):
        folder = ROOT / "benchmark" / (prefix + "_raw")
        paths = {p.stem: p for p in folder.glob("*.json")}
        assert set(paths) == {f"{prefix}-{k}-{i}" for k in ("vd", "base") for i in range(5)}
        pairs = {key: [] for key in SEEDS}
        workers = []
        for tag, path in sorted(paths.items()):
            doc = json.loads(path.read_bytes())
            assert doc["tag"] == tag and doc["done"] and not doc["status"] and doc["attn"] == "sdpa"
            worker = (doc["pid"], doc["utc"])
            assert worker not in seen
            seen.add(worker)
            kind = tag.split("-")[1]
            assert doc["model"] == ("base" if kind == "base" else "voice-design")
            actual = {}
            for r in doc["records"]:
                if r["role"] != "FORMAL_BENCHMARK":
                    continue
                key = (r["scenario"], r["seed"], r["backend"])
                assert key not in actual and r["id"] not in ids
                actual[key] = r
                ids.add(r["id"])
            assert len(actual) == 12
            workers.append(
                {
                    "tag": tag,
                    "pid": worker[0],
                    "commit": doc["commit"],
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            for scene, start in SEEDS.items():
                if not scene.startswith(kind + "_"):
                    continue
                for seed in range(start, start + 3):
                    x, y = (actual[scene, seed, b] for b in ("B1", backend))
                    assert x["cap"] == doc["generation"]["max_new_tokens"]
                    verify(x, y)
                    key = f"{scene}-{seed}"
                    values = {
                        "input": x["input_sha256"],
                        "tokens": x["tokens"]["sha256"],
                        "pcm": x["pcm"]["sha256"],
                    }
                    group = baselines.setdefault(key, {"hashes": values, "F2": [], "F4": []})
                    assert group["hashes"] == values, key
                    group[backend].append(x["wall_s"])
                    pairs[scene].append(
                        [
                            x["wall_s"],
                            y["wall_s"],
                            x["wall_s"] / y["wall_s"],
                            y["audio_s"] / y["wall_s"],
                            y["frames"],
                        ]
                    )
        scenes = {}
        for name, rows in pairs.items():
            assert len(rows) == 15
            x, y, r, rt, n = np.asarray(rows).T
            scenes[name] = {
                "pairs": len(rows),
                "B1_s": median(x),
                "graph_s": median(y),
                "speedup": median(r),
                "ratio_medians": median(x) / median(y),
                "realtime": median(rt),
                "pair_CI95": interval(r, 0),
                "cluster_CI95": interval(r.reshape(5, 3), 1),
                "replays": int(sum(n)),
            }
        out[backend] = {
            "workers": workers,
            "scenes": scenes,
            "exact": sum(len(r) for r in pairs.values()),
            "cold": 0,
            "fallbacks": 0,
            "vd_geomean": math.sqrt(scenes["vd_short"]["speedup"] * scenes["vd_tech"]["speedup"]),
        }
    assert len(baselines) == 12 and all(len(g["F2"]) == len(g["F4"]) == 5 for g in baselines.values())
    out["B1_cross_round_seconds"] = baselines
    long = json.loads((ROOT / "evidence/vdlong.json").read_bytes())
    x, y = long["records"]
    assert long["done"] and y["backend"] == "F2" and x["seed"] == y["seed"] == 104
    assert all(r["role"] == "LONG" and r["scenario"] == "vd_long" for r in (x, y))
    verify(x, y, False)
    out["long"] = {
        "speedup": x["wall_s"] / y["wall_s"],
        "frames": y["frames"],
        "capture_ms": sum(y["runtime"]["captured_this_run_ms"].values()),
    }
    return out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O")
    data = audit()
    print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
