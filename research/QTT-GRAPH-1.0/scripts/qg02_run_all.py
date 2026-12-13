#!/usr/bin/env python
"""qg02_run_all.py — QTT-GRAPH-1.0 QG02 capability-matrix driver.

Runs each G01–G12 probe of qg02_graph_matrix.py in its own subprocess with
timeout supervision (mission requirement: dangerous graph-capture tests must
execute in independent processes), captures per-test stdout/stderr logs, and
aggregates the per-test verdict JSON into
research/QTT-GRAPH-1.0/evidence/qg02/qg02_matrix.json.

Usage:
    .venv/Scripts/python.exe qg02_run_all.py            # all 12
    .venv/Scripts/python.exe qg02_run_all.py G01 G03    # subset
"""
import json
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PY = os.path.join(REPO, ".venv", "Scripts", "python.exe")
MATRIX_SCRIPT = os.path.join(HERE, "qg02_graph_matrix.py")
OUT_DIR = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "evidence", "qg02")

TIMEOUT_S = {
    "G01": 300, "G02": 300, "G03": 300, "G04": 300, "G05": 300,
    "G06": 900, "G07": 900, "G08": 900, "G09": 900, "G10": 900,
    "G11": 900, "G12": 300,
}
ORDER = ["G01", "G02", "G03", "G04", "G05", "G06", "G07",
         "G08", "G09", "G10", "G11", "G12"]


def run_one(tid):
    out_json = os.path.join(OUT_DIR, f"{tid}.json")
    log_path = os.path.join(OUT_DIR, f"{tid}.stdout.log")
    cmd = [PY, "-I", MATRIX_SCRIPT, "--test", tid, "--out", out_json]
    t0 = time.time()
    timed_out = False
    with open(log_path, "w", encoding="utf-8") as lf:
        try:
            r = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT,
                                timeout=TIMEOUT_S[tid], cwd=REPO, check=False)
            rc = r.returncode
        except subprocess.TimeoutExpired:
            rc, timed_out = -1, True
    elapsed = round(time.time() - t0, 1)
    verdict = None
    if os.path.exists(out_json):
        try:
            with open(out_json, encoding="utf-8") as f:
                verdict = json.load(f)
        except Exception:
            verdict = None
    if verdict is None:
        verdict = {"test": tid,
                   "status": "FAIL_TIMEOUT" if timed_out else "FAIL_NOJSON",
                   "rc": rc, "log": log_path}
    verdict["elapsed_s"] = elapsed
    verdict["timed_out"] = timed_out
    return verdict


def main():
    only = set(sys.argv[1:]) or None
    os.makedirs(OUT_DIR, exist_ok=True)
    results = {}
    for tid in ORDER:
        if only and tid not in only:
            continue
        print(f"[qg02] running {tid} ...", flush=True)
        v = run_one(tid)
        results[tid] = v
        print(f"[qg02] {tid}: {v['status']} ({v.get('elapsed_s')}s)", flush=True)
    with open(os.path.join(OUT_DIR, "qg02_matrix.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False, default=str)
    n_pass = sum(1 for v in results.values() if v["status"] == "PASS")
    print(f"[qg02] matrix: {n_pass}/{len(results)} PASS -> "
          f"{os.path.join(OUT_DIR, 'qg02_matrix.json')}")
    for tid, v in results.items():
        print(f"  {tid}: {v['status']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())