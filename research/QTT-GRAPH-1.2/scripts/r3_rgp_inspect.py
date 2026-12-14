#!/usr/bin/env python
"""r3_rgp_inspect.py - QTT-GRAPH-1.2 / R3-03 RGP trace structural inspection (no GUI, no GPU).

RGP 2.7.1.13 exposes no headless kernel-timeline export (verified: --help=profiling has no
export option; the GUI's 'Save Event timing CSV' is reachable only through the GUI). This tool
therefore extracts what IS mechanically recoverable from the container without decoding the
SQTT token stream:

  * container identity  : magic 'AMD_RDF ', header version, byte size, sha256
  * GPU / API identity  : printable device + API banner strings
  * code-object inventory: the kernel symbol names that RGP stored for the captured process
    ('amdhsa.kernels' metadata + '<name>.kd' symbol records), i.e. the kernels that were
    CONSTRUCTED in the captured process.  This is an inventory, not a dispatch order.

The distinction is stated explicitly in the outputs ('granularity': 'code_object_inventory')
so that it can never be mistaken for a dispatch timeline.

Output: kernel_sequence/rgp_inspect_<tag>.json
"""
from __future__ import annotations
import hashlib
import json
import os
import re
import sys

MAGIC = b"AMD_RDF "
KD = re.compile(rb"([A-Za-z_][A-Za-z0-9_.:<>$, ]{2,200}?)\.kd\x00")
NAMEISH = re.compile(rb"[\x20-\x7e]{1,200}")


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def main():
    p = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else None
    data = open(p, "rb").read()
    res = {"schema": "qtt-graph-1.2/rgp-inspect/1.0", "path": os.path.abspath(p),
           "bytes": len(data), "sha256": sha256_file(p),
           "magic": data[:8].decode("latin1"),
           "magic_ok": data[:8] == MAGIC,
           "header_version": int.from_bytes(data[8:12], "little"),
           "granularity": "code_object_inventory (NOT a dispatch timeline)",
           "amdhsa_kernels_markers": data.count(b"amdhsa.kernels"),
           "kd_symbols": 0, "kernel_names": [], "device_strings": [],
           "api_tokens": {}}
    names = set()
    for m in KD.finditer(data):
        s = m.group(1).decode("latin1").strip()
        if len(s) >= 4:
            names.add(s)
    res["kd_symbols"] = len(names)
    # keep plausible device-kernel names (exclude the rocclr runtime blitter helpers)
    k = sorted(n for n in names if not n.startswith("__amd_rocclr"))
    res["kernel_names"] = k
    res["rocclr_helpers"] = sorted(n for n in names if n.startswith("__amd_rocclr"))
    for tok in (b"gfx1100", b"Radeon RX 7900 XTX", b"HIP", b"rocm", b"MIOpen", b"miopen",
                b"Cijk", b"Tensile", b"rocblas", b"at::native", b"elementwise", b"softmax",
                b"gemm", b"flash", b"quant", b"copy", b"cat", b"embedding", b"layer_norm"):
        res["api_tokens"][tok.decode()] = data.count(tok)
    # device banner
    for m in re.finditer(rb"AMD Radeon [A-Za-z0-9 \-]{3,40}", data[:4096]):
        res["device_strings"].append(m.group().decode("latin1"))
    # group kernel names by family for a compact histogram
    fam = {}
    for n in k:
        if n.startswith("Cijk"): f = "Tensile/MIOpen GEMM (Cijk_*)"
        elif "flash" in n.lower(): f = "flash attention"
        elif "at::native" in n: f = "ATen native elementwise/reduction"
        elif "MIOpen" in n or "miopen" in n: f = "MIOpen"
        elif n.startswith("_Z"): f = "C++ mangled (aten/torch)"
        elif "hip" in n.lower(): f = "HIP runtime helper"
        else: f = "other"
        fam[f] = fam.get(f, 0) + 1
    res["kernel_family_histogram"] = fam
    if out:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
        print(json.dumps({k: res[k] for k in ("bytes", "sha256", "magic_ok", "header_version",
                                              "amdhsa_kernels_markers", "kd_symbols",
                                              "kernel_family_histogram")}, indent=1))
        print("sample kernel names:", res["kernel_names"][:8])
    else:
        print(json.dumps(res, indent=1)[:4000])


if __name__ == "__main__":
    main()
