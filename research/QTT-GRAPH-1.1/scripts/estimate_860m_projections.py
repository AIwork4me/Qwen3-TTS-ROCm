"""Weight-only accounting for recurrent single-vector projections on the pinned 1.7B model."""

import argparse
import json
from collections import Counter
from pathlib import Path


def layers(count, width, mlp, heads):
    # Q and O project to/from 16 * 128. K and V have 8 * 128 features.
    calls = Counter()
    for shape in [
        (2048, width),
        (width, 2048),
        (1024, width),
        (1024, width),
        (mlp, width),
        (mlp, width),
        (width, mlp),
    ]:
        calls[shape] += count
    calls[heads, width] += 1
    return calls


def estimate(calls, timings):
    def time_ms(name):
        return round(sum(n * timings[shape][name] for shape, n in calls.items()) / 1000, 3)

    return {
        "matrix_calls": sum(calls.values()),
        "logical_weight_bytes": sum(2 * rows * cols * n for (rows, cols), n in calls.items()),
        "estimated_stock_ms": time_ms("official_us"),
        "estimated_hip_ms": time_ms("hip_us"),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("gemv", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    timings = {(r["n"], r["k"]): r for r in json.loads(args.gemv.read_text())}
    talker = layers(28, 2048, 6144, 3072)
    # Only the last 14 of the 15 predictor steps are single-vector.
    # Exclude the biased projection and the two-token initial pass.
    pred = Counter({s: n * 14 for s, n in layers(5, 1024, 3072, 2048).items()})
    total = talker + pred
    assert timings.keys() == total.keys()
    result = {
        "talker": estimate(talker, timings),
        "predictor": estimate(pred, timings),
        "combined_per_frame": estimate(total, timings),
        "calls_per_shape": {f"{n}x{k}": total[n, k] for n, k in sorted(total)},
    }
    args.out.write_text(json.dumps(result, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
