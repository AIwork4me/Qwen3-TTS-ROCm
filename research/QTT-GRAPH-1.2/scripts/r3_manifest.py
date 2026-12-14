#!/usr/bin/env python
"""r3_manifest.py - SHA256 inventory of an evidence tree (no GPU).

  python r3_manifest.py <dir> [-o out.json] [--sums out.sha256] [--exclude '*.rgp']

Writes a sorted JSON inventory {path: {bytes, sha256, mtime}} plus an optional
sha256sum -c compatible list. Directories are walked deterministically.
"""
from __future__ import annotations
import argparse
import fnmatch
import hashlib
import json
import os
from datetime import datetime


def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--sums", default=None)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--root_label", default=None)
    a = ap.parse_args()
    root = os.path.abspath(a.dir)
    rows = {}
    for dp, dns, fns in os.walk(root):
        dns.sort()
        for fn in sorted(fns):
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, root).replace("\\", "/")
            if any(fnmatch.fnmatch(rel, pat) for pat in a.exclude):
                rows[rel] = {"excluded": True, "bytes": os.path.getsize(p)}
                continue
            try:
                rows[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p),
                             "mtime": datetime.fromtimestamp(os.path.getmtime(p)).isoformat(timespec="seconds")}
            except OSError as e:
                rows[rel] = {"error": str(e)}
    inv = {"schema": "qtt-graph-1.2/manifest/1.0", "root": root,
           "label": a.root_label or os.path.basename(root.rstrip("/")),
           "generated_at": datetime.now().isoformat(timespec="seconds"),
           "file_count": len(rows), "total_bytes": sum(v.get("bytes", 0) for v in rows.values()),
           "files": rows}
    out = a.out or os.path.join(root, "SHA256_INVENTORY.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(inv, f, indent=1, sort_keys=True)
    if a.sums:
        with open(a.sums, "w", encoding="utf-8") as f:
            for rel, v in sorted(rows.items()):
                if "sha256" in v:
                    f.write(v["sha256"] + "  " + rel + "\n")
    print(json.dumps({"root": root, "files": len(rows), "bytes": inv["total_bytes"],
                      "out": out}, indent=1))


if __name__ == "__main__":
    main()
