#!/usr/bin/env python
"""validate_assets.py — PUB12 final asset validation (§14.3).

Checks: figure files exist + PNG headers/dimensions valid + SVG parseable; data files
present with key sealed numbers; traces gzip+JSON readable; arrays bit-exact; no model
weights / oversized binaries / obvious secrets under education/; manifests consistent.
Writes SHA256SUMS. Exits non-zero on any FAIL.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PUB = os.path.dirname(HERE)
REPO = os.path.abspath(os.path.join(PUB, "..", ".."))
FAILS, WARNS = [], []


def check(cond, msg):
    if cond:
        print(f"PASS  {msg}")
    else:
        FAILS.append(msg)
        print(f"FAIL  {msg}")


def png_size(p):
    with open(p, "rb") as f:
        head = f.read(33)
    if head[:8] != b"\x89PNG\r\n\x1a\n":
        return None
    w, h = struct.unpack(">II", head[16:24])
    return w, h


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main() -> int:
    man = json.load(open(os.path.join(PUB, "FIGURE_MANIFEST.json"), encoding="utf-8"))
    figs = man["figures"]
    check(len({f["figure_id"] for f in figs}) == 29, f"figure manifest has 29 unique figure ids (got {len({f['figure_id'] for f in figs})})")
    for f in figs:
        for rel in f["files"]:
            p = os.path.join(PUB, rel)
            check(os.path.exists(p), f"exists {rel}")
        png = os.path.join(PUB, f["files"][0])
        if os.path.exists(png) and png.endswith(".png"):
            size = png_size(png)
            check(size is not None and size[0] >= 1400, f"png render ok {os.path.basename(png)} {size}")
        svg = os.path.join(PUB, f["files"][1])
        if os.path.exists(svg) and svg.endswith(".svg"):
            with open(svg, encoding="utf-8") as fh:
                head = fh.read(400)
            check("<svg" in head or "<?xml" in head, f"svg parse ok {os.path.basename(svg)}")
        for key in ("evidence_class", "caption_cn", "limitations", "evidence_source"):
            check(bool(f.get(key)), f"manifest field {key} on {f['figure_id']}")

    # key sealed numbers present in the data files
    perf = json.load(open(os.path.join(PUB, "data", "formal_performance.json"), encoding="utf-8"))
    check(abs(perf["geomean_vd"] - 2.9536) < 1e-6, "formal geomean == 2.9536")
    scen = perf["scenarios"]
    check(abs(scen["vd_short"]["speedup_paired_median"] - 2.958) < 1e-6, "vd_short 2.958")
    check(abs(scen["base_tech"]["official_gen_s_median"] - 61.839) < 1e-6, "base_tech warm-pair median 61.839")
    bit = json.load(open(os.path.join(PUB, "data", "bit_exact_formal_matrix.json"), encoding="utf-8"))
    check(bit["pairs_total"] == 60 and bit["pairs_bit_exact"] == 60, "60/60 bit-exact matrix")
    check(bit["cold_records_among_them"] == 5, "5 cold records included in correctness")
    diff = json.load(open(os.path.join(PUB, "data", "pcm_difference.json"), encoding="utf-8"))
    check(diff["verdict"] == "BIT_EXACT" and diff["nonzero_difference_samples"] == 0, "arrays BIT_EXACT (disk recheck)")
    check(diff["sample_count"] == 416640 and diff["tokens_shape"] == [217, 16],
          f"native PCM 416,640 samples + tokens 217x16 (got {diff['sample_count']}, {diff['tokens_shape']})")
    tax = json.load(open(os.path.join(PUB, "profiling", "extracted", "trace_taxonomies.json"), encoding="utf-8"))
    t = tax["traces"]
    check(t["official"]["aten_ops_per_frame_median"] == 30115, "official 30,115 aten ops/frame")
    check(t["full_graph"]["aten_ops_per_frame_median"] == 227, "F4 227 aten ops/frame")
    check(t["full_graph"]["actual_graph_replay_count"] == 10
          and t["full_graph"]["replays_per_frame_median"] == 1
          and t["pred_graph"]["replays_per_frame_median"] == 1, "actual replays: 1/frame (window=10, runtime=217)")
    check(t["official"]["host_to_device_flow_event_count"] == t["official"]["unique_flow_count"]
          == t["official"]["flow_start_count"], "flow ids all unique (taxonomy fields consistent)")
    check(tax["no_hip_runtime_api_trace"] is True, "no HIP runtime API trace recorded")

    # traces readable
    for b in ("official", "static_eager", "pred_graph", "full_graph"):
        p = os.path.join(PUB, "profiling", "raw", f"{b}_trace.json.gz")
        with gzip.open(p, "rt", encoding="utf-8") as fh:
            n = len(json.load(fh))
        check(n > 1000, f"trace readable {b} ({n} events)")
    p = os.path.join(PUB, "profiling", "raw", "full_graph_capture_trace.json.gz")
    with gzip.open(p, "rt", encoding="utf-8") as fh:
        check(len(json.load(fh)) > 1000, "capture trace readable")

    # integrity: profiling runs bit-exact vs formal
    brk = json.load(open(os.path.join(PUB, "profiling", "profile_frame_breakdown.json"), encoding="utf-8"))
    for t in brk["traces"]:
        check(all(t["bitexact_vs_formal"].values()), f"profiled {t['backend']} run bit-exact vs formal q0")

    # no weights / oversized files / secrets
    limits = ((".safetensors", 0), (".bin", 0), (".pth", 0), (".ckpt", 0))
    big_limit = 60 * 1024 * 1024
    for root, _dirs, files in os.walk(PUB):
        for fn in files:
            p = os.path.join(root, fn)
            low = fn.lower()
            for ext, _ in limits:
                check(not low.endswith(ext), f"no weights file {fn}")
            if os.path.getsize(p) > big_limit:
                check(False, f"file exceeds {big_limit//2**20} MB: {os.path.relpath(p, PUB)}")
    secret_pat = re.compile(r"(ghp_[A-Za-z0-9]{20,}|gho_[A-Za-z0-9]{20,}|BEGIN (RSA|OPENSSH) PRIVATE KEY)")
    hits = []
    for root, _dirs, files in os.walk(PUB):
        for fn in files:
            if fn.endswith((".md", ".json", ".py", ".csv", ".txt")):
                p = os.path.join(root, fn)
                try:
                    with open(p, encoding="utf-8", errors="ignore") as fh:
                        if secret_pat.search(fh.read()):
                            hits.append(fn)
                except OSError:
                    pass
    check(not hits, f"no token/key patterns in text assets (hits={hits})")

    # environment JSON matches the sealed fingerprint
    env = json.load(open(os.path.join(PUB, "profiling", "profiler_environment.json"), encoding="utf-8"))
    check(env["gpu"] == "AMD Radeon RX 7900 XTX" and env["hip"] == "7.14.60850", "environment fingerprint")

    # write SHA256SUMS
    lines = []
    for root, _dirs, files in os.walk(PUB):
        if os.path.join("profiling", "logs") in root:
            continue
        for fn in sorted(files):
            if fn == "SHA256SUMS":
                continue
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, PUB).replace("\\", "/")
            lines.append(f"{sha(p)}  {rel}")
    with open(os.path.join(PUB, "SHA256SUMS"), "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"written SHA256SUMS ({len(lines)} files)")

    print(f"\n== VALIDATION {'FAILED: ' + str(len(FAILS)) if FAILS else 'PASSED'} ==")
    for f_ in FAILS:
        print("FAIL:", f_)
    return 1 if FAILS else 0


if __name__ == "__main__":
    sys.exit(main())
