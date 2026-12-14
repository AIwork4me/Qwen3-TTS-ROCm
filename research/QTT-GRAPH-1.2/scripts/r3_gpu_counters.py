#!/usr/bin/env python
r"""r3_gpu_counters.py - QTT-GRAPH-1.2: Windows GPU Engine counter summary.

typeperf sampled '\GPU Engine(*)\Utilization Percentage' (1 s) for the whole benchmark run. The
instances are per (pid, engine); this tool sums the engines of the benchmark process (and of any
process for the total) and writes benchmarks/GPU_ENGINE_UTILIZATION.csv.

Counter semantics (documented by Microsoft): per-engine utilisation percentage sampled by the
driver, 0..100 per engine instance. Summing across engine instances of one process is the
"sum of engine utilisation", which may exceed 100 with concurrent engines; it is NOT the same
quantity as the CUDA-event GPU span ratio and is reported separately.
"""
from __future__ import annotations
import csv
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RAW = os.path.join(ROOT, "benchmarks", "raw")
OUT = os.path.join(ROOT, "benchmarks", "GPU_ENGINE_UTILIZATION.csv")
ENG = re.compile(r"pid_(\d+)")


def main():
    rows = []
    for p in sorted(glob.glob(os.path.join(RAW, "gpu_*.csv"))):
        tag = os.path.basename(p)[4:-4]
        with open(p, encoding="utf-8", errors="replace") as f:
            rdr = csv.reader(f)
            header = next(rdr, None)
            if not header:
                continue
            util_idx = [i for i, h in enumerate(header) if "Utilization" in h]
            if not util_idx:
                continue
            per_sample = []
            for r in rdr:
                if len(r) < len(header):
                    continue
                tot = 0.0
                mx = 0.0
                for i in util_idx:
                    try:
                        v = float(r[i] or 0)
                    except ValueError:
                        continue
                    if not (0.0 <= v <= 100.0):      # typeperf emits bogus samples when an
                        continue                     # instance disappears; drop them
                    tot += v
                    mx = max(mx, v)
                per_sample.append((tot, mx))
        if not per_sample:
            continue
        tots = [x[0] for x in per_sample]
        mxs = [x[1] for x in per_sample]
        tots.sort(); mxs.sort()
        rows.append({"run": tag, "samples": len(per_sample),
                     "gpu_engine_sum_mean_pct": round(sum(tots) / len(tots), 2),
                     "gpu_engine_sum_p95_pct": round(tots[int(0.95 * len(tots)) - 1], 2),
                     "gpu_engine_sum_max_pct": round(tots[-1], 2),
                     "busiest_engine_mean_pct": round(sum(mxs) / len(mxs), 2),
                     "busiest_engine_max_pct": round(mxs[-1], 2)})
    if rows:
        with open(OUT, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
    for r in rows:
        print(r)
    return 0


if __name__ == "__main__":
    sys.exit(main())
