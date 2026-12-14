#!/usr/bin/env python
"""push_via_api_pub.py — publish the QTT-GRAPH-1.1-PUB education branch (git transport blocked).

Same proven mechanism as research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py
(blobs -> tree on the remote base -> commit -> ref, via the GitHub REST API with `gh`),
with per-request retry:

  branch  : research/qtt-graph-1.1-publication-evidence
  prefix  : education/               (everything this mission owns; nothing else)

The published tree starts from REMOTE main (a735a3b, PR #6 merged), so the PR contains
exactly the education/ additions. Draft PR only; main is never merged or force-pushed.

Usage (from the repository root):
  .venv/Scripts/python.exe education/qwen3-tts-hip-graph/scripts/push_via_api_pub.py --dry-run
  QTT_PUSH_CONFIRM=yes .venv/Scripts/python.exe \\
      education/qwen3-tts-hip-graph/scripts/push_via_api_pub.py --pr education/qwen3-tts-hip-graph/PR_BODY.md
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SLUG = "AIwork4me/Qwen3-TTS-ROCm"
BRANCH = "research/qtt-graph-1.1-publication-evidence"
PREFIXES = ("education/",)
TITLE = ("Education: Publication-grade Qwen3-TTS HIP Graph research evidence and real GPU "
         "profiling on RX 7900 XTX")


def git(*a: str) -> bytes:
    return subprocess.run(["git", *a], cwd=REPO, check=True, capture_output=True).stdout


def _gh_once(method: str, path: str, body: dict | None) -> subprocess.CompletedProcess:
    cmd = ["gh", "api", "-X", method, f"repos/{SLUG}/{path}"]
    if body is not None:
        cmd += ["--input", "-"]
    return subprocess.run(cmd, input=json.dumps(body).encode() if body is not None else None,
                          capture_output=True)


def gh(method: str, path: str, body: dict | None = None, retries: int = 4) -> dict:
    last = ""
    for attempt in range(retries):
        r = _gh_once(method, path, body)
        if r.returncode == 0:
            return json.loads(r.stdout) if r.stdout.strip() else {}
        last = r.stderr.decode(errors="replace")
        transient = ("Connection reset" in last or "timed out" in last or "blocked" in last
                     or "500" in last or "502" in last or "504" in last)
        if transient and attempt < retries - 1:
            wait = 2 ** attempt * 3
            print(f"  [retry {attempt + 1}/{retries}] {method} {path}: {last[:120]}... wait {wait}s")
            time.sleep(wait)
            continue
        raise RuntimeError(f"gh api {method} {path} failed: {last[:400]}")
    raise RuntimeError(f"gh api {method} {path} failed after retries: {last[:400]}")


def gh_opt(method: str, path: str, body: dict | None = None) -> dict | None:
    try:
        return gh(method, path)
    except RuntimeError as e:
        if "404" in str(e) or "Not Found" in str(e):
            return None
        raise


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--pr", default=None)
    a = ap.parse_args()
    assert os.environ.get("QTT_PUSH_CONFIRM") == "yes" or a.dry_run, \
        "refusing to publish without --dry-run or QTT_PUSH_CONFIRM=yes"

    rows = git("diff", "--name-status", "main..HEAD").decode().splitlines()
    entries, skipped, total = [], [], 0
    for row in rows:
        parts = row.split("\t")
        status, path = parts[0], parts[-1]
        if not any(path.startswith(p) for p in PREFIXES):
            skipped.append(path)
            continue
        if status.startswith("D"):
            entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
            continue
        data = git("show", f"HEAD:{path}")
        total += len(data)
        if a.dry_run:
            entries.append({"path": path, "size": len(data)})
            continue
        blob = gh("POST", "git/blobs", {"content": base64.b64encode(data).decode(),
                                        "encoding": "base64"})
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": blob["sha"]})
        if len(entries) % 25 == 0:
            print(f"  uploaded {len(entries)} blobs ({total / 2**20:.1f} MB so far)", flush=True)
    print(f"{len(entries)} files to publish under {', '.join(PREFIXES)} ({total / 2**20:.2f} MB); "
          f"outside prefixes (not published): {len(skipped)}")
    if a.dry_run:
        for e in entries:
            print("  ", e["path"], e.get("size", "-"))
        return 0

    ref = gh_opt("GET", f"git/ref/heads/{BRANCH.replace('/', '%2F')}")
    if ref:
        parent = ref["object"]["sha"]
        base_tree = gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    else:
        parent = gh("GET", "branches/main")["commit"]["sha"]
        base_tree = gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    tree = gh("POST", "git/trees", {"base_tree": base_tree, "tree": entries})["sha"]
    local = git("log", "--format=%h %s", "main..HEAD").decode().strip()
    msg = git("log", "-1", "--format=%B", "HEAD").decode()
    message = (f"{msg.strip()}\n\nLocal commits (unrelated local history, content re-created "
               f"on top of {parent[:7]}):\n{local}\n")
    commit = gh("POST", "git/commits", {"message": message, "tree": tree, "parents": [parent]})["sha"]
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
