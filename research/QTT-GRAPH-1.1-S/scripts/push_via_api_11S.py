#!/usr/bin/env python
"""push_via_api_11S.py — publish the QTT-GRAPH-1.1-S research branch when git transport is blocked.

Same mechanism as research/QTT-GRAPH-1.0/scripts/push_via_api.py (blobs -> tree on the remote
base -> commit -> ref, via the GitHub REST API with `gh`), generalised to the 1.1-S mission:

  branch : research/qtt-graph-1.1-bit-exact-native-pytorch
  prefixes published (everything this mission owns):
      research/QTT-GRAPH-1.0/    (runtime + scripts + evidence updated this round)
      research/QTT-GRAPH-1.1/    (QGC07-12 scripts/evidence; .eval-venv/eval_models are gitignored)
      research/QTT-GRAPH-1.1-S/  (this mission's deliverables)
      reports/QTT-GRAPH-1.1/     (statistical correction / quality gate reports)

The published tree starts from REMOTE main (7d26f05b, which already contains PR #3), so the
1.0 prefix entries only replace files this mission actually changed. Draft PR only; main is
never merged or force-pushed.

Usage (from the repository root):
  .venv/Scripts/python.exe research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py --dry-run
  .venv/Scripts/python.exe research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py --pr research/QTT-GRAPH-1.1-S/PR_BODY.md
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
SLUG = "AIwork4me/Qwen3-TTS-ROCm"
BRANCH = "research/qtt-graph-1.1-bit-exact-native-pytorch"
PREFIXES = ("research/QTT-GRAPH-1.0/", "research/QTT-GRAPH-1.1/", "research/QTT-GRAPH-1.1-S/",
            "reports/QTT-GRAPH-1.1/")
TITLE = "QTT-GRAPH-1.1-S (draft): bit-exact ~3x HIP-graph acceleration of official PyTorch inference"


def git(*a: str) -> bytes:
    return subprocess.run(["git", *a], cwd=REPO, check=True, capture_output=True).stdout


def gh(method: str, path: str, body: dict | None = None) -> dict:
    cmd = ["gh", "api", "-X", method, f"repos/{SLUG}/{path}"]
    if body is not None:
        cmd += ["--input", "-"]
    r = subprocess.run(cmd, input=json.dumps(body).encode() if body is not None else None, capture_output=True)
    if r.returncode != 0:
        raise RuntimeError(f"gh api {method} {path} failed: {r.stderr.decode(errors='replace')[:400]}")
    return json.loads(r.stdout) if r.stdout.strip() else {}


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
    ap.add_argument("--pr", default=None, help="open a Draft PR with this markdown file as body")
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
        sha = json.loads(subprocess.run(
            ["gh", "api", "-X", "POST", f"repos/{SLUG}/git/blobs", "--input", "-"],
            input=json.dumps({"content": base64.b64encode(data).decode(), "encoding": "base64"}).encode(),
            capture_output=True, check=True).stdout)["sha"]
        entries.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
    print(f"{len(entries)} files to publish under {', '.join(PREFIXES)} ({total / 2**20:.2f} MB); "
          f"outside prefixes (not published): {len(skipped)}")
    if a.dry_run:
        for e in entries:
            print("  ", e["path"], e.get("size", "-"))
        return 0

    ref = gh_opt("GET", f"git/ref/heads/{BRANCH.replace('/', '%2F')}")
    if ref:                                   # fast-forward our own branch
        parent, base_tree = ref["object"]["sha"], gh("GET", f"git/commits/{ref['object']['sha']}")["tree"]["sha"]
    else:
        parent = gh("GET", "branches/main")["commit"]["sha"]
        base_tree = gh("GET", f"git/commits/{parent}")["tree"]["sha"]
    tree = gh("POST", "git/trees", {"base_tree": base_tree, "tree": entries})["sha"]
    local = git("log", "--format=%h %s", "main..HEAD").decode().strip()
    msg = git("log", "-1", "--format=%B", "HEAD").decode()
    message = f"{msg.strip()}\n\nLocal commits (unrelated local history, content re-created on top of {parent[:7]}):\n{local}\n"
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
