#!/usr/bin/env python
"""diag_toolchain.py — QTT-GRAPH-1.0 / R1: is there ANY kernel-fusion path in this environment?
(Triton, Inductor GPU codegen, native compilers). Pure inspection, nothing is installed.

Output: research/QTT-GRAPH-1.0/evidence/r1/toolchain_probe.json
"""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
import torch  # noqa: E402

res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "os": platform.platform(), "torch": torch.__version__,
       "hip": torch.version.hip, "triton_module": importlib.util.find_spec("triton") is not None,
       "compilers_on_PATH": {c: shutil.which(c) for c in ("cl", "clang", "clang-cl", "gcc", "g++", "hipcc", "nvcc", "llvm-mc")}}
try:
    from torch.utils._triton import has_triton
    res["torch_utils_has_triton"] = bool(has_triton())
except Exception as e:  # noqa: BLE001
    res["torch_utils_has_triton"] = f"{type(e).__name__}: {e}"[:200]
res["inductor_importable"] = importlib.util.find_spec("torch._inductor") is not None
res["conclusion"] = ("no kernel-fusion path: Triton unavailable and no native compiler on PATH, so torch.compile / "
                     "Inductor cannot generate GPU kernels here; all optimisation must come from graph replay "
                     "of the official kernels") if (not res["triton_module"] and not res["torch_utils_has_triton"]
                                                     and not any(res["compilers_on_PATH"].values())) else "inspect"
os.makedirs(os.path.join(MISSION, "evidence", "r1"), exist_ok=True)
json.dump(res, open(os.path.join(MISSION, "evidence", "r1", "toolchain_probe.json"), "w", encoding="utf-8"), indent=1)
print(json.dumps(res, indent=1))
