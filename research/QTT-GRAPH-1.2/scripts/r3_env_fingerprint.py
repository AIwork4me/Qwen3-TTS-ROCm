#!/usr/bin/env python
"""r3_env_fingerprint.py - QTT-GRAPH-1.2 environment fingerprint (no GPU context created).

Reads versions from package metadata / version files instead of importing torch, so it can
run while a measurement is in flight without perturbing the GPU.
"""
from __future__ import annotations
import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.2", "environment")


def meta(dist):
    try:
        from importlib.metadata import version
        return version(dist)
    except Exception as e:  # noqa: BLE001
        return f"UNAVAILABLE ({e.__class__.__name__})"


def torched():
    v = {}
    p = os.path.join(REPO, ".venv", "Lib", "site-packages", "torch", "version.py")
    if os.path.exists(p):
        ns = {}
        exec(open(p, encoding="utf-8").read(), ns)  # noqa: S102 - local version file
        v = {k: ns.get(k) for k in ("__version__", "hip", "cuda", "git_version")}
    return v


def sha256_file(p, chunk=1 << 20):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def run(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, shell=False)
        return (r.stdout or "").strip()
    except Exception as e:  # noqa: BLE001
        return f"ERROR {e}"


def main():
    os.makedirs(OUT, exist_ok=True)
    fp = {"schema": "qtt-graph-1.2/environment/1.0",
          "experiment": "QTT-GRAPH-1.2-R3",
          "generated_at": datetime.now().isoformat(timespec="seconds"),
          "os": {"platform": platform.platform(), "version": platform.version(),
                 "build": run(["cmd", "/c", "ver"]), "machine": platform.machine()},
          "python": {"executable": sys.executable, "version": sys.version,
                     "venv": os.path.join(REPO, ".venv")},
          "torch": torched(),
          "packages": {d: meta(d) for d in (
              "torch", "transformers", "tokenizers", "numpy", "soundfile", "safetensors",
              "accelerate", "huggingface-hub", "python-soundfile", "matplotlib", "pandas",
              "scipy", "pytest", "qwen-tts", "qwen3-tts")},
          }
    # GPU / driver (registry + dxdiag-free)
    fp["gpu"] = {
        "name": run(["powershell", "-NoProfile", "-Command",
                     "(Get-CimInstance Win32_VideoController | Where-Object {$_.Name -match 'Radeon'}) | "
                     "Select-Object -First 1 -Property Name,DriverVersion,DriverDate,AdapterRAM,"
                     "VideoProcessor | ConvertTo-Json -Compress"]),
        "hip_runtime_dll": run(["powershell", "-NoProfile", "-Command",
                                "(Get-Item C:/Windows/System32/amdhip64_7.dll -ErrorAction SilentlyContinue).VersionInfo.FileVersion"]),
        "amdhip64_7_dll_sha256": (sha256_file("C:/Windows/System32/amdhip64_7.dll")
                                  if os.path.exists("C:/Windows/System32/amdhip64_7.dll") else None),
    }
    # TDR settings must be recorded as evidence that nothing was changed
    fp["tdr"] = {}
    for name in ("TdrDelay", "TdrDdiDelay", "TdrLevel"):
        v = run(["powershell", "-NoProfile", "-Command",
                 f"(Get-ItemProperty 'HKLM:/SYSTEM/CurrentControlSet/Control/GraphicsDrivers' -Name {name} "
                 f"-ErrorAction SilentlyContinue).{name}"])
        fp["tdr"][name] = v if v else "UNSET (driver default)"
    # toolchain
    rd = "C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872"
    fp["rgp"] = {"suite_dir": rd, "present": os.path.isdir(rd)}
    for f in ("RadeonDeveloperPanelCLI.exe", "RadeonGPUProfiler.exe", "RadeonDeveloperService.exe"):
        p = os.path.join(rd, f)
        if os.path.exists(p):
            fp["rgp"][f] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p),
                            "file_version": run(["powershell", "-NoProfile", "-Command",
                                                 f"(Get-Item '{p}').VersionInfo.FileVersion"])}
    # model snapshot
    models = os.path.join(REPO, "models")
    snap = {}
    for root, _dirs, files in os.walk(models):
        for f in files:
            p = os.path.join(root, f)
            rel = os.path.relpath(p, models).replace("\\", "/")
            snap[rel] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}
    fp["model_snapshot"] = {"root": models, "files": snap,
                            "aggregate_sha256": hashlib.sha256(
                                "".join(f"{k}={v['sha256']}\n" for k, v in sorted(snap.items())).encode()).hexdigest(),
                            "file_count": len(snap),
                            "total_bytes": sum(v["bytes"] for v in snap.values())}
    with open(os.path.join(OUT, "environment_fingerprint.json"), "w", encoding="utf-8") as f:
        json.dump(fp, f, indent=1, ensure_ascii=False)
    print(json.dumps(fp, indent=1)[:4000])
    print("WROTE", os.path.join(OUT, "environment_fingerprint.json"))


if __name__ == "__main__":
    main()
