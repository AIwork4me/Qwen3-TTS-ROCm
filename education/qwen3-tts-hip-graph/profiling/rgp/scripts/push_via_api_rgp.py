#!/usr/bin/env python
"""push_via_api_rgp.py — publish the QTT-GRAPH-1.1-RGP branch via the GitHub REST API.

git transport is blocked on this network (same as all prior missions); everything is
re-created on the remote through blobs -> tree -> commit -> ref.

  branch   : research/qtt-graph-1.1-rgp-profiling
  base     : remote PR #7 head 010c472 (research/qtt-graph-1.1-publication-evidence) —
             this branch DEPENDS on PR #7 (mission RGP07: PR #7 unmerged → branch off its
             verified HEAD). Locally that content is commit d695edc in the QTT-PUB worktree
             (C:/Users/Rocm/Desktop/Qwen-TTS/QTT-PUB) where the branch is staged.
  prefix   : education/qwen3-tts-hip-graph/profiling/rgp/
  raw .rgp : NOT pushed (up to 263 MB) — they live in the draft release
             `qtt-rgp-profiles-evidence`; SHA256SUMS in this directory records them.

Usage (run from the QTT-PUB worktree root with the venv python):
  <venv-python> -I education/qwen3-tts-hip-graph/profiling/rgp/scripts/push_via_api_rgp.py --dry-run
  QTT_PUSH_CONFIRM=yes <venv-python> -I .../push_via_api_rgp.py --pr <body.md>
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
LOCAL_BASE = "d695edc"          # local twin of remote 010c472 (PR #7 head)
REMOTE_BASE_REF = "research/qtt-graph-1.1-publication-evidence"
PREFIX = "education/qwen3-tts-hip-graph/profiling/rgp/"
TITLE = "QTT-GRAPH-1.1-RGP (draft): native Windows GPU kernel timeline via Radeon GPU Profiler"


def git(*a: str) -> bytes:
    return subprocess.run(["git", *a], cwd=REPO, check=True, capture_output=True).stdout


def gh(method: str, path: str, body: dict | None = None) -> dict:
    cmd = ["gh", "api", "-X", method, f"repos/{SLUG}/{path}"]
    if body is not None:
        cmd += ["--input", "-"]
    r = subprocess.run(cmd, input=json.dumps(body).encode() if body is not None else None,
                       capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"gh api {method} {path} failed: {r.stderr.decode(errors='replace')[:400]}")
    return json.loads(r.stdout) if (r.stdout or b"").strip() else {}


def gh_opt(method: str, path: str, body: dict | None = None) -> dict | None:
    try:
        return gh(method, path, body)
    except RuntimeError as e:
        if "404" in str(e) or "Not Found" in str(e):
            return None
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pr", default=None, help="open a Draft PR with this markdown body file")
    a = ap.parse_args()
    assert os.environ.get("QTT_PUSH_CONFIRM") == "yes" or a.dry_run, \
        "refusing to publish without --dry-run or QTT_PUSH_CONFIRM=yes"

    rows = git("diff", "--name-status", f"{LOCAL_BASE}..HEAD").decode().splitlines()
    entries, skipped, total = [], [], 0
    for row in rows:
        parts = row.split("\t")
        status, path = parts[0], parts[-1]
        if not path.startswith(PREFIX):
            skipped.append(path)
            continue
        if status.startswith("D"):
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
            continue
        if path.endswith(".rgp"):
            skipped.append(path + " (release asset)")
            continue
        data = git("show", f"HEAD:{path}")
        total += len(data)
        if a.dry_run:
            entries.append({"path": path, "size": len(data)})
            continue
        sha = json.loads(subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{SLUG}/git/blobs", "--input", "-"],
            input=json.dumps({"content": base64.b64encode(data).decode(), "encoding": "base64"}).encode(),
            capture_output=True, check=True).stdout)["sha"]
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
    print(f"{len(entries)} files under {PREFIX} ({total / 2**20:.2f} MB); skipped {len(skipped)}")
    for s in skipped:
        print("  skip:", s)
    if a.dry_run:
        for e in entries:
            print("  ", e.get("path"), e.get("size", "-"))
        ref = gh("GET", f"git/ref/heads/{REMOTE_BASE_REF.replace('/', '%2F')}")
        print("remote base:", ref["object"]["sha"], "(expect 010c472...)")
        return 0

    base_ref = gh("GET", f"git/ref/heads/{REMOTE_BASE_REF.replace('/', '%2F')}")
    parent = base_ref["object"]["sha"]
    base_tree = gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    tree = gh("POST", "git/trees", {"base_tree": base_tree, "tree": entries})["sha"]
    msg = git("log", "-1", "--format=%B", "HEAD").decode()
    message = (f"{msg.strip()}\n\nPublished via REST API on top of PR #7 head {parent[:7]} "
               f"(branch depends on research/qtt-graph-1.1-publication-evidence; unrelated local "
               f"history re-created content-wise).\n")
    commit = gh("POST", "git/commits", {"message": message, "tree": tree, "parents": [parent]})["sha"]
    ref = gh_opt("GET", f"git/ref/heads/{BRANCH.replace('/', '%2F')}")
    if ref:
        gh("PATCH", f"git/refs/heads/{BRANCH.replace('/', '%2F')}", {"sha": commit, "force": False})
    else:
        gh("POST", "git/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit})
    print(f"published {commit} -> {SLUG}:{BRANCH} (parent {parent[:7]})")
    if a.pr:
        r = subprocess.run(["gh", "pr", "create", "--repo", SLUG, "--base", "main", "--head", BRANCH,
                            "--draft", "--title", TITLE, "--body-file", a.pr],
                           cwd=REPO, capture_output=True)
        print((r.stdout or r.stderr).decode(errors="replace")[:600])
    return 0


if __name__ == "__main__":
    sys.exit(main())
