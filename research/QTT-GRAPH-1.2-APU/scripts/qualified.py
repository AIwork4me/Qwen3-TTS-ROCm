"""Opt-in F2 research loader for the exact APU stack. Unmatched hosts keep official generation."""

import ctypes
import hashlib
import json
import platform
import subprocess
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path

from run import GraphRuntime, loader, torch
from torch.nn.attention import SDPBackend, sdpa_kernel

study = Path(__file__).resolve().parents[1]


def matches(alias):
    if (
        sys.platform != "win32"
        or alias not in ("voice-design", "base")
        or not torch.cuda.is_available()
        or torch.cuda.current_device() != 0
    ):
        return False
    # A fresh measurement on a different host must never grant itself qualification.
    data = (study / "evidence/environment.json").read_bytes()
    if (
        hashlib.sha256(data).hexdigest()
        != "c107bc72dac5e7054ed78378fc3a79f45ef669633373d7f3abf7a0edc43b1593"
    ):
        return False
    env = json.loads(data)
    p = torch.cuda.get_device_properties(0)
    if (platform.platform(), platform.python_version(), p.name, p.gcnArchName, torch.version.hip) != (
        env["os"],
        env["python"],
        env["gpu"],
        env["arch"],
        env["hip"],
    ):
        return False
    if any(version(k) != v for k, v in env["versions"].items()):
        return False
    driver = subprocess.check_output(
        [
            "powershell.exe",
            "-NoProfile",
            "-NonInteractive",
            "-Command",
            "(Get-CimInstance Win32_VideoController | Where-Object Name -like '*8060S*').DriverVersion",
        ],
        timeout=15,
        text=True,
    ).strip()
    if "Driver Version: " + driver not in env["dxdiag"]:
        return False
    runtime = ctypes.c_int()
    hip = ctypes.WinDLL(str(Path(sys.prefix) / "Lib/site-packages/_rocm_sdk_core/bin/amdhip64_7.dll"))
    if hip.hipRuntimeGetVersion(ctypes.byref(runtime)) != 0 or runtime.value != env["hip_runtime"]:
        return False
    path = Path(loader.models.resolve_path(alias))
    key = "Qwen3-TTS-12Hz-1.7B-" + ("VoiceDesign" if alias == "voice-design" else "Base")
    files = env["models"][key]["files"]
    if {
        p.relative_to(path).as_posix()
        for p in path.rglob("*")
        if p.suffix in (".json", ".safetensors", ".txt", ".bin")
    } != set(files):
        return False
    for rel, digest in files.items():
        with (path / rel).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                return False
    return True


@contextmanager
def research_model(alias):
    """Use only for the single-request BF16 sampling API studied here. Serial use only."""
    try:
        ok = matches(alias)
    except (OSError, RuntimeError, ValueError, LookupError, ImportError, subprocess.SubprocessError):
        ok = False
    if not ok:
        yield loader.load(alias), None
        return
    with sdpa_kernel(SDPBackend.MATH):
        model = loader.load(alias, attn_implementation="sdpa")
        if next(model.model.talker.parameters()).dtype != torch.bfloat16:
            yield model, None
            return
        with GraphRuntime(model, "pred_graph") as runtime:
            yield model, runtime
