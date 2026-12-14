#!/usr/bin/env python
"""r3_verify.py - verify a SHA256SUMS manifest against the files on disk."""
from __future__ import annotations
import hashlib
import os
import sys


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    if len(sys.argv) < 2:
        print("usage: r3_verify.py <SHA256SUMS> [root]"); return 2
    sums = sys.argv[1]
    root = sys.argv[2] if len(sys.argv) > 2 else os.path.dirname(os.path.abspath(sums))
    ok = bad = miss = 0
    for line in open(sums, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        digest, rel = line.split(None, 1)
        p = os.path.join(root, rel.strip())
        if not os.path.exists(p):
            miss += 1; print("MISSING", rel); continue
        if sha(p) != digest:
            bad += 1; print("MISMATCH", rel)
        else:
            ok += 1
    print(f"verified={ok} mismatch={bad} missing={miss}")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
