"""Read HIP attribute numbers from the installed Windows SDK header."""

import ctypes
import json
import platform
import re
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path

from run import ROOT, D, hashlib, sha, stamp, torch

sdk = Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core"
header = (sdk / "include/hip/hip_runtime_api.h").read_text(encoding="utf8")
body = header[
    header.index("hipDeviceAttributeCudaCompatibleBegin =") : header.index(
        "hipDeviceAttributeVendorSpecificBegin ="
    )
]
values = {}
i = 0
for entry in re.sub(r"//[^\n]*", "", body).split(","):
    if not entry.strip():
        continue
    k, _, v = entry.partition("=")
    if v.strip():
        i = int(v) if v.strip().isdigit() else values[v.strip()]
    values[k.strip()] = i
    i += 1
lib = ctypes.WinDLL(str(sdk / "bin/amdhip64_7.dll"))
p = torch.cuda.get_device_properties(0)
attrs = {}
for k in (
    "WarpSize",
    "MultiprocessorCount",
    "PhysicalMultiProcessorCount",
    "ClockRate",
    "MemoryClockRate",
    "Integrated",
):
    v = ctypes.c_int()
    key = values["hipDeviceAttribute" + k]
    rc = lib.hipDeviceGetAttribute(ctypes.byref(v), key, 0)
    attrs[k] = [key, rc, v.value]
runtime = ctypes.c_int()
assert lib.hipRuntimeGetVersion(ctypes.byref(runtime)) == 0
dx = (D / "dx.txt").read_text(encoding="utf8", errors="replace")
out = {
    "utc": stamp(),
    "python": platform.python_version(),
    "os": platform.platform(),
    "gpu": p.name,
    "arch": p.gcnArchName,
    "torch_memory": p.total_memory,
    "hip": torch.version.hip,
    "hip_runtime": runtime.value,
    "hip_attributes": attrs,
    "sdk_header": sha(header.encode()),
    "dxdiag": [
        s.strip()
        for s in dx.splitlines()
        if re.match(
            r"^\s*(Processor|Memory|Available OS Memory|Card name|Display Memory|Dedicated Memory|Shared Memory|Driver Version):",
            s,
        )
    ][:8],
    "power": subprocess.check_output(["powercfg", "/getactivescheme"])
    .decode("utf8", errors="replace")
    .strip(),
    "versions": {
        x: version(x)
        for x in (
            "torch",
            "rocm",
            "rocm-sdk-core",
            "transformers",
            "torchaudio",
            "qwen-tts",
            "accelerate",
            "numpy",
        )
    },
    "models": {},
    "profiler": str(torch.profiler.supported_activities()),
}
for path in ROOT.glob("models/*"):
    out["models"][path.name] = {
        "local_revision": path.resolve().name,
        "files": {
            f.relative_to(path).as_posix(): hashlib.file_digest(f.open("rb"), "sha256").hexdigest()
            for f in path.rglob("*")
            if f.is_file() and f.suffix in (".json", ".safetensors", ".txt")
        },
    }
(D / "environment.json").write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf8")
print(out["hip_attributes"], out["dxdiag"], out["profiler"])
