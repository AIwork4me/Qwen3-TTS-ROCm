"""publish_1_1.py — QTT-GRAPH-1.1 / QGC16: publish the 1.1 deliverables through the GitHub
REST API (git transport blocked on this network; see push_via_api.py for the method).

Three publications:
  1. research branch update  -> existing Draft PR #3 (AIwork4me/Qwen3-TTS-ROCm)
  2. production runtime PR   -> new branch runtime/qtt-runtime-1.1.0 + Draft PR (same repo)
  3. RVL integration PR      -> new branch feat/tts-accelerated-backend + Draft PR
                                (AIwork4me/ROCm-Visual-Lab)

Method per publication: diff the local tree against the remote base commit (content
comparison via git ls-tree), upload changed blobs, build one tree, one commit, move/create
the ref. Nothing is merged; all PRs stay DRAFT. Run with --dry-run first.

Usage (repo root):
  .venv/Scripts/python.exe research/QTT-GRAPH-1.1/scripts/publish_1_1.py --dry-run
  .venv/Scripts/python.exe research/QTT-GRAPH-1.1/scripts/publish_1_1.py
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import subprocess
import sys

QTT_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
RVL_REPO = os.path.join(QTT_REPO, "..", "rvl-work", "ROCm-Visual-Lab")


def git(repo, *a: str) -> bytes:
    return subprocess.run(["git", *a], cwd=repo, check=True, capture_output=True).stdout


def gh(repo_slug: str, method: str, path: str, body: dict | None = None, ok404=False):
    cmd = ["gh", "api", "-X", method, f"repos/{repo_slug}/{path}"]
    if body is not None:
        cmd += ["--input", "-"]
    last = ""
    for attempt in range(4):                     # transient TLS timeouts retry
        r = subprocess.run(cmd, input=json.dumps(body).encode() if body is not None else None, capture_output=True)
        if r.returncode == 0:
            return json.loads(r.stdout) if r.stdout.strip() else {}
        last = r.stderr.decode(errors="replace")
        if "404" in last or "Not Found" in last:
            if ok404:
                return None
            break
        import time
        time.sleep(3 + 3 * attempt)
    raise RuntimeError(f"gh api {method} {repo_slug}/{path} failed: {last[:300]}")


def remote_ls_tree(slug: str, sha: str) -> dict[str, str]:
    """path -> blob sha of the remote commit (recursive)."""
    out = gh(slug, "GET", f"git/trees/{sha}?recursive=1")
    return {e["path"]: e["sha"] for e in out.get("tree", []) if e["type"] == "blob"}


def local_tree(repo: str, rev: str) -> dict[str, str]:
    out = git(repo, "ls-tree", "-r", rev).decode()
    return {line.split("\t")[1]: line.split()[2] for line in out.splitlines() if line}


def publish(repo_path: str, slug: str, local_rev: str, remote_base: str, branch: str,
            allowed_prefixes: tuple[str, ...], title: str, body_path: str, dry: bool,
            pr_number: int | None = None, base_branch: str = "main") -> str:
    print(f"\n=== {slug} :: {branch} (base {remote_base[:8]}) ===")
    local = local_tree(repo_path, local_rev)
    base = remote_ls_tree(slug, remote_base)
    changes: dict[str, str | None] = {}
    for path, sha in local.items():
        if not any(path.startswith(p) for p in allowed_prefixes):
            continue
        if path not in base:
            changes[path] = sha                # added/changed vs remote
        elif base[path] != sha:
            changes[path] = sha
    for path in base:
        if any(path.startswith(p) for p in allowed_prefixes) and path not in local:
            changes[path] = None               # deleted on our side
    print(f"changed files vs remote base: {len(changes)}")
    for p in sorted(changes)[:40]:
        print("  ", ("DEL " if changes[p] is None else "ADD/CHG "), p)
    if len(changes) > 40:
        print(f"   ... and {len(changes) - 40} more")
    if dry or not changes:
        return ""
    # Build the FULL tree = base tree with our changes applied (deletions removed).
    full = dict(base)
    for path, sha in changes.items():
        if sha is None:
            full.pop(path, None)
        else:
            full[path] = sha
    tree_items = []
    for path, sha in sorted(full.items()):
        tree_items.append({"path": path, "mode": "100644", "type": "blob", "sha": sha})
    # upload new blobs for changed paths whose sha is unknown remotely
    for path, sha in sorted(changes.items()):
        if sha is None:
            continue
        if path in base and base[path] == sha:
            continue
        data = git(repo_path, "show", f"{local_rev}:{path}")
        blob = gh(slug, "POST", "git/blobs", {"content": base64.b64encode(data).decode(), "encoding": "base64"})
        for it in tree_items:
            if it["path"] == path:
                it["sha"] = blob["sha"]
        print(f"  blob {path} ({len(data)//1024} KiB)")
    tree = gh(slug, "POST", "git/trees", {"base_tree": remote_base, "tree": tree_items})
    commit = gh(slug, "POST", "git/commits", {"message": title, "tree": tree["sha"], "parents": [remote_base]})
    from urllib.parse import quote
    try:
        gh(slug, "PATCH", f"git/refs/{quote('heads/' + branch, safe='')}",
           {"sha": commit["sha"], "force": True})   # draft branches re-publish from base
        print(f"ref updated: {branch} -> {commit['sha'][:10]}")
    except RuntimeError:
        gh(slug, "POST", "git/refs", {"ref": f"refs/heads/{branch}", "sha": commit["sha"]})
        print(f"ref created: {branch} -> {commit['sha'][:10]}")
    body = open(body_path, encoding="utf-8").read() if os.path.exists(body_path) else ""
    if pr_number:
        pr = gh(slug, "PATCH", f"pulls/{pr_number}", {"title": title})
        print(f"PR #{pr_number} retargeted to {commit['sha'][:10]}")
    else:
        pr = gh(slug, "POST", "pulls", {"title": title, "head": branch, "base": base_branch,
                                        "body": body, "draft": True})
        print(f"Draft PR #{pr['number']}: {pr['html_url']}")
    return pr.get("number")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", choices=["research", "runtime", "rvl"], default=None)
    a = ap.parse_args()
    qtt_main = gh("AIwork4me/Qwen3-TTS-ROCm", "GET", "branches/main")["commit"]["sha"]
    rvl_main = gh("AIwork4me/ROCm-Visual-Lab", "GET", "branches/main")["commit"]["sha"]
    print(f"remote mains: QTT {qtt_main[:10]} | RVL {rvl_main[:10]}")
    head = git(QTT_REPO, "rev-parse", "HEAD").decode().strip()

    if a.only in (None, "research"):
        # PR #3 (QTT-GRAPH-1.0) was MERGED into main at 2026-12-13T13:16Z; the 1.1
        # revision therefore ships as a NEW branch + Draft PR on top of current main.
        publish(QTT_REPO, "AIwork4me/Qwen3-TTS-ROCm", head, qtt_main,
                "research/qtt-graph-1.1",
                ("research/QTT-GRAPH-1.0/", "research/QTT-GRAPH-1.1/", "reports/QTT-GRAPH-1.1/", "runtime/", ".gitignore"),
                "QTT-GRAPH-1.1 (draft): scientific closure, evidence governance, runtime fixes, production package (QGC00-QGC16)",
                os.path.join(QTT_REPO, "research/QTT-GRAPH-1.1/PR_BODY_11.md"),
                a.dry_run, pr_number=4)
    if a.only in (None, "runtime"):
        publish(QTT_REPO, "AIwork4me/Qwen3-TTS-ROCm", head, qtt_main,
                "runtime/qtt-runtime-1.1.0", ("runtime/",),
                "runtime: qtt_runtime 1.1.0 — production graph backend package (gated, revocable)",
                os.path.join(QTT_REPO, "runtime/PR_BODY.md"),
                a.dry_run, pr_number=5)
    if a.only in (None, "rvl"):
        rvl_head = git(RVL_REPO, "rev-parse", "HEAD").decode().strip()
        publish(RVL_REPO, "AIwork4me/ROCm-Visual-Lab", rvl_head, rvl_main,
                "feat/tts-accelerated-backend",
                ("accel.py", "media.py", "voice.py", "studio.py", "render.py"),
                "feat: optional accelerated TTS backend (auto; safe fallback) + clean-Windows media compat",
                os.path.join(QTT_REPO, "research/QTT-GRAPH-1.1/RVL_PR_BODY.md"),
                a.dry_run, pr_number=10)
    return 0


if __name__ == "__main__":
    sys.exit(main())
