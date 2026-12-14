#!/usr/bin/env python
"""r3_deliver_api.py - QTT-GRAPH-1.2 delivery through the GitHub Git Data API.

Needed because this host's git transport cannot POST to github.com:443 in this session
(ls-remote works, fetch fails with a connection reset), while api.github.com works.

Steps: resolve the PR #9 branch head -> create a blob for every pack file -> build one tree
with base_tree = that commit's tree -> create the commit -> fast-forward the branch ref.
No force push; if the ref has moved it fails and nothing is changed.
"""
from __future__ import annotations
import base64, json, os, subprocess, sys, time, urllib.request

REPO = "AIwork4me/Qwen3-TTS-ROCm"
BRANCH = "research/qtt-graph-1.1-rgp-profiling"
PACK = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SKIP_DIRS = {"__pycache__", ".pytest_cache"}
SKIP_FILES = {"repo_allrefs.bundle"}
SKIP_EXT = {".rgp"}
API = "https://api.github.com"


def token():
    return subprocess.run(["gh", "auth", "token"], capture_output=True, text=True).stdout.strip()


def call(method, path, body=None, tok=""):
    req = urllib.request.Request(API + path, method=method,
                                 data=(json.dumps(body).encode() if body is not None else None),
                                 headers={"Authorization": f"token {tok}",
                                          "Accept": "application/vnd.github+json",
                                          "User-Agent": "qtt-r3-delivery",
                                          "Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


def main():
    tok = token()
    if not tok:
        print("no gh token"); return 1
    ref = call("GET", f"/repos/{REPO}/git/ref/heads/{BRANCH}", tok=tok)
    head = ref["object"]["sha"]
    print("branch head", head)
    commit = call("GET", f"/repos/{REPO}/git/commits/{head}", tok=tok)
    base_tree = commit["tree"]["sha"]
    print("base tree", base_tree)

    entries = []
    blobs = 0
    t0 = time.time()
    for dp, dns, fns in os.walk(PACK):
        dns[:] = [d for d in dns if d not in SKIP_DIRS and d != ".git"]
        for fn in sorted(fns):
            if fn in SKIP_FILES or os.path.splitext(fn)[1] in SKIP_EXT:
                continue
            p = os.path.join(dp, fn)
            rel = os.path.relpath(p, os.path.dirname(PACK)).replace("\\", "/")
            data = open(p, "rb").read()
            if len(data) > 20 * 1024 * 1024:
                print("skip large", rel, len(data)); continue
            b = call("POST", f"/repos/{REPO}/git/blobs",
                     {"content": base64.b64encode(data).decode(), "encoding": "base64"}, tok=tok)
            entries.append({"path": rel, "mode": "100644", "type": "blob", "sha": b["sha"]})
            blobs += 1
            if blobs % 25 == 0:
                print("blobs", blobs, "elapsed", round(time.time() - t0, 1), flush=True)
    print("total blobs", blobs)
    tree = call("POST", f"/repos/{REPO}/git/trees",
                {"base_tree": base_tree, "tree": entries}, tok=tok)
    msg = ("QTT-GRAPH-1.2-R3: real-model F4 timeline evidence, controlled B1/F1/F2/F4 benchmark, "
           "hardware attribution and scientific closure\n\n"
           "- current reference requalified (13 cold processes, 227 frames, one codes hash, EOS stop)\n"
           "- real F4 RGP capture obtained and validated (193 MB, SHA256 88c8051d...); kernel-level "
           "export blocked by toolchain (documented)\n"
           "- controlled benchmark: B1 22.646s / F1 19.642s / F2 12.343s / F4 10.210s (2.218x)\n"
           "- attribution: 99.8% of the saving is the removal of intra-frame GPU submission stalls; "
           "kernel time unchanged (41.541 ms/frame, 8,308 graph nodes)\n"
           "- ablations, 9 figures, AMD toolchain reproducer, tests and SHA256 manifest")
    newc = call("POST", f"/repos/{REPO}/git/commits",
                {"message": msg, "tree": tree["sha"], "parents": [head]}, tok=tok)
    print("new commit", newc["sha"])
    upd = urllib.request.Request(
        f"{API}/repos/{REPO}/git/refs/heads/{BRANCH}", method="PATCH",
        data=json.dumps({"sha": newc["sha"], "force": False}).encode(),
        headers={"Authorization": f"token {tok}", "Accept": "application/vnd.github+json",
                 "User-Agent": "qtt-r3-delivery", "Content-Type": "application/json"})
    with urllib.request.urlopen(upd, timeout=60) as r:
        res = json.loads(r.read().decode())
    print("ref updated ->", res["object"]["sha"])
    json.dump({"branch": BRANCH, "base": head, "commit": newc["sha"], "tree": tree["sha"],
               "files": len(entries), "blobs": blobs},
              open(os.path.join(PACK, "reports", "GITHUB_DELIVERY.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
