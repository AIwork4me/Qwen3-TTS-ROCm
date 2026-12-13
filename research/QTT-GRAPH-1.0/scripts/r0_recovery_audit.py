#!/usr/bin/env python
"""r0_recovery_audit.py — QTT-GRAPH-1.0 / R0.1+R0.2: integrity audit of the
research tree and the local checkpoints after the interrupted session.

Read-only. Produces a machine-readable report:
  research/QTT-GRAPH-1.0/evidence/r0_recovery_audit.json

Checks
  source : AST parse + compile of every .py under the mission dir, JSON parse of
           every .json, one-JSON-object-per-line for the ledger (.jsonl),
           byte scan for the corruption marker "2 :=" and for abnormal
           temp/patch file names, sha256 of every evidence file.
  model  : safetensors structural integrity (header + declared tensor extents
           must cover the file exactly) and sha256 of every weight file. The
           ".ok" marker files are NOT accepted as integrity evidence.

Usage:
  .venv/Scripts/python.exe r0_recovery_audit.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import struct
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
MISSION = os.path.abspath(os.path.join(HERE, ".."))
REPO = os.path.abspath(os.path.join(MISSION, "..", ".."))
OUT = os.path.join(MISSION, "evidence", "r0_recovery_audit.json")
CORRUPTION_MARKERS = ("2 :=", "None2 :=", "_2 :=")
ODD_NAME = re.compile(r"(_p\d+_[a-z]\.txt|_patch_.*\.txt|\.orig$|\.rej$|\.bak$|\.tmp$|\.swp$)")


def sha256_file(path: str, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def check_safetensors(path: str) -> dict:
    """A safetensors file is complete iff header + declared data span == size."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        (hdr_len,) = struct.unpack("<Q", f.read(8))
        if not (0 < hdr_len < min(size - 8, 200 * 2**20)):
            return {"ok": False, "reason": f"implausible header length {hdr_len}"}
        header = json.loads(f.read(hdr_len).decode("utf-8"))
    end = max(v["data_offsets"][1] for k, v in header.items() if k != "__metadata__")
    span = 8 + hdr_len + end
    n_params = sum(
        __import__("math").prod(v["shape"]) for k, v in header.items() if k != "__metadata__"
    )
    dtypes = sorted({v["dtype"] for k, v in header.items() if k != "__metadata__"})
    return {"ok": span == size, "size_bytes": size, "declared_span_bytes": span,
            "n_tensors": len([k for k in header if k != "__metadata__"]),
            "n_params": n_params, "dtypes": dtypes,
            "header_metadata": header.get("__metadata__")}


def scan_text(path: str) -> list[str]:
    hits = []
    try:
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if any(m in line for m in CORRUPTION_MARKERS):
                    hits.append(f"{i}: {line.rstrip()[:160]}")
    except (UnicodeDecodeError, OSError):
        pass
    return hits


def main() -> int:
    rep = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "repo": REPO, "git": {}, "source": {},
           "corruption": {}, "evidence_sha256": {}, "models": {}}

    def git(*a):
        return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True,
                              encoding="utf-8").stdout.strip()

    rep["git"] = {"head": git("rev-parse", "HEAD"), "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
                  "log": git("log", "--format=%h %H %s", "-5").splitlines(),
                  "status": git("status", "--short", "--untracked-files=all").splitlines(),
                  "remotes": git("remote", "-v").splitlines() or None}

    # ---- source checks -----------------------------------------------------
    py_fail, json_fail, hits, odd = [], [], {}, []
    for root, dirs, files in os.walk(MISSION):
        for fn in sorted(files):
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, MISSION).replace("\\", "/")
            if ODD_NAME.search(fn):
                odd.append(rel)
            ext = os.path.splitext(fn)[1].lower()
            # this script and its own report name the markers in their text
            # (documentation reference, not contamination) -> excluded
            if p not in (os.path.abspath(__file__), OUT) and \
                    ext in (".py", ".json", ".jsonl", ".md", ".txt", ".sh", ".ps1", ".log"):
                h = scan_text(p)
                if h:
                    hits[rel] = h
            if ext == ".py":
                try:
                    src = open(p, encoding="utf-8").read()
                    ast.parse(src, rel)
                    compile(src, rel, "exec")
                except Exception as e:  # noqa: BLE001
                    py_fail.append(f"{rel}: {type(e).__name__}: {e}")
            elif ext == ".json":
                try:
                    json.load(open(p, encoding="utf-8"))
                except Exception as e:  # noqa: BLE001
                    json_fail.append(f"{rel}: {type(e).__name__}: {e}")
            elif ext == ".jsonl":
                dec, bad, n = json.JSONDecoder(), [], 0
                for i, line in enumerate(open(p, encoding="utf-8").read().split("\n"), 1):
                    if not line.strip():
                        continue
                    pos, k = 0, 0
                    while pos < len(line):
                        try:
                            _, pos = dec.raw_decode(line, pos)
                            k += 1
                        except Exception as e:  # noqa: BLE001
                            bad.append(f"line {i}: {e}")
                            break
                    if k != 1:
                        bad.append(f"line {i}: {k} JSON objects on one line")
                    n += k
                if bad:
                    json_fail.extend(f"{rel}: {b}" for b in bad)
                rep["source"].setdefault("jsonl", {})[rel] = {"objects": n, "valid": not bad}
    rep["source"].update({"python_files_checked": sum(
        1 for r, d, fs in os.walk(MISSION) for f in fs if f.endswith(".py")),
        "python_failures": py_fail, "json_failures": json_fail,
        "odd_temp_or_patch_files": odd})
    rep["corruption"] = {"markers": list(CORRUPTION_MARKERS), "files_with_marker": hits}

    # ---- evidence hashes ---------------------------------------------------
    ev = os.path.join(MISSION, "evidence")
    for root, dirs, files in os.walk(ev):
        for fn in sorted(files):
            if os.path.join(root, fn) == OUT:
                continue
            p = os.path.join(root, fn)
            rep["evidence_sha256"][os.path.relpath(p, MISSION).replace("\\", "/")] = sha256_file(p)

    # ---- checkpoint integrity ---------------------------------------------
    mroot = os.path.join(REPO, "models")
    for d in sorted(os.listdir(mroot)):
        mdir = os.path.join(mroot, d)
        if not os.path.isdir(mdir):
            continue
        info = {"files": {}, "safetensors": {}}
        for root, dirs, files in os.walk(mdir):
            for fn in sorted(files):
                p = os.path.join(root, fn)
                rel = os.path.relpath(p, mdir).replace("\\", "/")
                info["files"][rel] = os.path.getsize(p)
                if fn.endswith(".safetensors"):
                    info["safetensors"][rel] = check_safetensors(p)
                    info["safetensors"][rel]["sha256"] = sha256_file(p)
                elif os.path.getsize(p) < 64 * 2**20 and fn != ".ok":
                    info.setdefault("small_sha256", {})[rel] = sha256_file(p)
        info["ok_marker_present"] = os.path.exists(os.path.join(mdir, ".ok"))
        info["structurally_complete"] = all(v["ok"] for v in info["safetensors"].values()) \
            and bool(info["safetensors"])
        rep["models"][d] = info

    rep["verdict"] = {
        "python_ok": not py_fail, "json_ok": not json_fail,
        "no_corruption_marker": not hits, "no_odd_temp_files": not odd,
        "checkpoints_structurally_complete": all(m["structurally_complete"]
                                                 for m in rep["models"].values()),
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(rep, f, indent=2, ensure_ascii=False)
    print(json.dumps(rep["verdict"], indent=2))
    print("git:", rep["git"]["head"], rep["git"]["branch"])
    for d, m in rep["models"].items():
        for rel, s in m["safetensors"].items():
            print(f"  {d}/{rel}: complete={s['ok']} params={s['n_params']:,} dtypes={s['dtypes']} sha256={s['sha256'][:16]}…")
    return 0 if all(rep["verdict"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
