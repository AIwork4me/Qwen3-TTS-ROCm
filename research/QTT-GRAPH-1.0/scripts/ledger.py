#!/usr/bin/env python
"""ledger.py — append-only writer for research/QTT-GRAPH-1.0/EXPERIMENT_LEDGER.jsonl.

One JSON object per physical line, LF endings, UTF-8. Refuses duplicate ids.

Usage:
  ledger.py append --id R1-QG02-001 --phase R1 --title "..." --status COMPLETED \
      --evidence path/or/commit [--notes "long text"]
  ledger.py append --entry entry.json          # all fields from a JSON file
  ledger.py validate                            # one-object-per-line + unique ids
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
LEDGER = os.path.join(HERE, "..", "EXPERIMENT_LEDGER.jsonl")
REQUIRED = ("id", "phase", "title", "status", "evidence", "notes")


def _load():
    rows = []
    with open(LEDGER, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows.append((i, json.loads(line)))
    return rows


def validate() -> int:
    bad, ids = [], set()
    for i, row in _load():
        if row.get("id") in ids:
            bad.append(f"line {i}: duplicate id {row.get('id')}")
        ids.add(row.get("id"))
        missing = [k for k in REQUIRED if k not in row]
        if missing:
            bad.append(f"line {i}: missing {missing}")
    raw = open(LEDGER, "rb").read()
    if b"\r\n" in raw:
        bad.append("CRLF line ending present")
    print(f"{len(ids)} entries, sha256 {hashlib.sha256(raw).hexdigest()[:16]}…, "
          f"{'VALID' if not bad else 'INVALID'}")
    for b in bad:
        print("  " + b)
    return 0 if not bad else 1


def append(entry: dict) -> int:
    ids = {row.get("id") for _, row in _load()}
    if entry["id"] in ids:
        print(f"refusing: duplicate id {entry['id']}", file=sys.stderr)
        return 2
    entry = {"id": entry["id"], "ts": entry.get("ts") or time.strftime("%Y-%m-%dT%H:%M:%S+08:00"),
             **{k: entry[k] for k in ("phase", "title", "status", "evidence", "notes")},
             **{k: v for k, v in entry.items() if k not in REQUIRED + ("ts",)}}
    raw = open(LEDGER, "rb").read()
    with open(LEDGER, "ab") as f:
        f.write((("" if raw.endswith(b"\n") or not raw else "\n")
                 + json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8"))
    print(f"appended {entry['id']}")
    return validate()


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("append")
    a.add_argument("--entry")
    a.add_argument("--id"), a.add_argument("--phase"), a.add_argument("--title")
    a.add_argument("--status"), a.add_argument("--evidence"), a.add_argument("--notes")
    a.add_argument("--extra", help="JSON dict merged into the entry")
    sub.add_parser("validate")
    ns = ap.parse_args()
    if ns.cmd == "validate":
        return validate()
    if ns.entry:
        entry = json.load(open(ns.entry, encoding="utf-8"))
    else:
        entry = {k: getattr(ns, k) for k in REQUIRED}
    if ns.extra:
        entry.update(json.loads(ns.extra))
    return append(entry)


if __name__ == "__main__":
    sys.exit(main())
