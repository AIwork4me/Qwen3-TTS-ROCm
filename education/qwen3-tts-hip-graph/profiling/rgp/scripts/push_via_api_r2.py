#!/usr/bin/env python
"""push_via_api_r2.py — publish the R2 deliverable on top of PR #9's verified remote head.

git transport to github.com is blocked on this network (same as PR #6/#7/#9), so the
commit is re-created through the REST API: blobs -> tree (on the parent's tree) -> commit
-> ref update. Unlike push_via_api_rgp.py this does NOT rebase onto PR #7: it commits on
top of the CURRENT remote head of the branch, so PR #9 stays a linear history.

Everything under PREFIX is uploaded (updated docs + new r2/ pack). .rgp traces are NEVER
uploaded - they live in the draft release.

Usage (from the QTT-PUB worktree root):
  <venv-python> -I education/qwen3-tts-hip-graph/profiling/rgp/scripts/push_via_api_r2.py --dry-run
  QTT_PUSH_CONFIRM=yes <venv-python> -I .../push_via_api_r2.py --message-file <msg.txt>
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".."))
SLUG = "AIwork4me/Qwen3-TTS-ROCm"
BRANCH = "research/qtt-graph-1.1-rgp-profiling"
PREFIX = "education/qwen3-tts-hip-graph/profiling/rgp/"


def gh(method: str, path: str, body: dict | None = None) -> dict:
    cmd = ["gh", "api", "-X", method, f"repos/{SLUG}/{path}"]
    if body is not None:
        cmd += ["--input", "-"]
    r = subprocess.run(cmd, input=json.dumps(body).encode() if body is not None else None,
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"gh api {method} {path} failed: {r.stderr.decode(errors='replace')[:400]}")
    return json.loads(r.stdout) if (r.stdout or b"").strip() else {}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--message-file", default=None)
    a = ap.parse_args()
    assert os.environ.get("QTT_PUSH_CONFIRM") == "yes" or a.dry_run, \
        "refusing to publish without --dry-run or QTT_PUSH_CONFIRM=yes"

    files = []
    root = os.path.join(REPO, PREFIX)
    for dirpath, _dirs, names in os.walk(root):
        for n in names:
            full = os.path.join(dirpath, n)
            rel = os.path.relpath(full, REPO).replace(os.sep, "/")
            if rel.endswith(".rgp"):
                continue
            files.append((rel, full))
    files.sort()
    total = sum(os.path.getsize(f) for _r, f in files)
    print(f"{len(files)} files under {PREFIX} ({total / 2**20:.2f} MB)")

    if a.dry_run:
        for rel, full in files:
            print("  ", rel, os.path.getsize(full))
        ref = gh("GET", f"git/ref/heads/{BRANCH.replace('/', '%2F')}")
        print("remote head:", ref["object"]["sha"])
        return 0

    ref = gh("GET", f"git/ref/heads/{BRANCH.replace('/', '%2F')}")
    parent = ref["object"]["sha"]
    base_tree = gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    entries = []
    for i, (rel, full) in enumerate(files):
        with open(full, "rb") as fh:
            data = fh.read()
        sha = json.loads(subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{SLUG}/git/blobs", "--input", "-"],
            input=json.dumps({"content": base64.b64encode(data).decode(), "encoding": "base64"}).encode(),
            capture_output=True, check=True).stdout)["sha"]
        entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": sha})
        if (i + 1) % 25 == 0:
            print(f"  uploaded {i + 1}/{len(files)}")
    tree = gh("POST", "git/trees", {"base_tree": base_tree, "tree": entries})["sha"]
    message = "QTT-GRAPH-1.1-RGP-R2: reference recovery FAIL + large-graph root cause"
    if a.message_file:
        with open(a.message_file, encoding="utf-8") as fh:
            message = fh.read()
    commit = gh("POST", "git/commits", {"message": message, "tree": tree, "parents": [parent]})["sha"]
    gh("PATCH", f"git/refs/heads/{BRANCH.replace('/', '%2F')}", {"sha": commit, "force": False})
    print(f"published {commit} (parent {parent[:12]}) -> {SLUG}:{BRANCH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
