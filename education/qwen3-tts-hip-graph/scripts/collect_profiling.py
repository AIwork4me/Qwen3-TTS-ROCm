#!/usr/bin/env python
"""collect_profiling.py — QTT-GRAPH-1.1-PUB / PUB04 real-machine profiling.

Subcommands
  capability   probe what the profiler stack supports on this Windows ROCm box
               (torch.profiler activities, GPU kernel events, chrome trace export,
               cuda events, installed AMD tools). No model, no qtt import.
  phases       run B1/F1/F2/F4 on the frozen vd_short seed-101 workload with
               per-frame and per-phase CPU wall timestamps + replay counters,
               no profiler overhead. Writes profile_frame_breakdown.json.
  trace        same backends, torch.profiler active on a predetermined contiguous
               window of stable decode frames; writes one chrome-trace .json.gz
               per backend plus an event summary CSV. Bit-exactness of the profiled
               run is checked against the formal q0 records.

Run from the repository root (worktree) with QWEN3_TTS_ROCM_MODELS_DIR set.
This script writes ONLY under education/qwen3-tts-hip-graph/.
"""
from __future__ import annotations

import argparse
import functools
import gzip
import hashlib
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
PUB = os.path.dirname(HERE)                       # education/qwen3-tts-hip-graph
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR",
                      r"C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\models")
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

import numpy as np  # noqa: E402
import torch  # noqa: E402


def jdump(obj, path, gz=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    payload = json.dumps(obj, indent=1, ensure_ascii=False, default=str)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write(payload)
    else:
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
    print(f"written {path}", flush=True)


# --------------------------------------------------------------------------- #
def cmd_capability() -> int:
    out = {"schema": "qtt-pub/profiler-capability", "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "torch": torch.__version__, "hip": torch.version.hip, "cuda_build": torch.version.cuda,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
           "cc": torch.cuda.get_device_capability(0) if torch.cuda.is_available() else None}
    out["tools_on_path"] = {t: shutil.which(t) for t in
                            ("rocprof", "rocprofv2", "rocprofv3", "omniperf", "omnitrace",
                             "hipTrace", "rocm-smi", "rocminfo", "hipcc", "perfetto")}
    # HIP activity tracing needs roctracer/rocprofiler shared libraries (Linux kineto
    # backends); record whether torch ships any on this Windows stack.
    torch_lib = os.path.join(os.path.dirname(torch.__file__), "lib")
    out["torch_lib_dir"] = torch_lib
    out["hip_activity_libs_in_torch_lib"] = [f for f in os.listdir(torch_lib)
                                             if any(s in f.lower() for s in
                                                    ("roctracer", "rocprofiler", "kineto"))] \
        if os.path.isdir(torch_lib) else []
    out["env_flags"] = {k: v for k, v in os.environ.items()
                        if any(s in k.upper() for s in ("KINETO", "ROCTRACER", "ROCPROF",
                                                        "HIPRTC", "MIOPEN"))
                        and len(v) < 300}
    # torch.cuda.Event timing on the ROCm backend
    ev = {"torch_cuda_event_ok": None, "event_elapsed_ms": None}
    try:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        x = torch.randn(512, 512, device="cuda", dtype=torch.bfloat16)
        torch.cuda.synchronize(); a.record()
        for _ in range(50):
            x = x @ x
        b.record(); torch.cuda.synchronize()
        ev["torch_cuda_event_ok"] = True
        ev["event_elapsed_ms"] = round(a.elapsed_time(b), 3)
    except Exception as e:  # noqa: BLE001
        ev["torch_cuda_event_ok"] = False
        ev["error"] = repr(e)
    out["cuda_event"] = ev
    # wall clock resolution
    out["perf_counter_ns_resolution"] = float(time.perf_counter_ns() - time.perf_counter_ns())

    # torch.profiler with CUDA activity: the decisive probe
    prof_out = {"profiler_import": True}
    try:
        from torch.profiler import ProfilerActivity, profile  # noqa: F401
        acts = [ProfilerActivity.CPU, ProfilerActivity.CUDA]
        a = torch.randn(64, 64, device="cuda", dtype=torch.bfloat16)
        for _ in range(3):
            a = a @ a
        torch.cuda.synchronize()
        with profile(activities=acts) as prof:
            y = a @ a
            z = torch.relu(y)
            torch.cuda.synchronize()
        evs = prof.events()
        ka = prof.key_averages()
        prof_out["n_events"] = len(evs)
        # classify event device side: CUDA kernel events carry device_type CUDA (and
        # .device_type == DeviceType.CUDA); look at raw rows too.
        from torch.autograd.profiler_util import FunctionEvent  # noqa: F401
        kern = [e for e in evs if str(getattr(e, "device_type", "")).endswith("CUDA")]
        prof_out["n_device_cuda_events"] = len(kern)
        prof_out["device_cuda_sample_keys"] = [
            {"name": e.key[:80], "self_device_time_us": getattr(e, "self_device_time_total", None)}
            for e in kern[:8]]
        prof_out["top_rows"] = [
            {"key": r.key[:80], "cuda_time_us": getattr(r, "device_time_total", None),
             "count": r.count} for r in ka[:10]]
        # chrome trace export + category census
        tr_path = os.path.join(PUB, "profiling", "raw", "capability_probe_trace.json")
        prof.export_chrome_trace(tr_path)
        with open(tr_path, encoding="utf-8") as f:
            tr = json.load(f)
        if isinstance(tr, dict):
            events = tr.get("traceEvents") or []
            if not isinstance(events, list):
                events = []
        else:                                  # some builds write a bare list
            events = tr if isinstance(tr, list) else []
        cats = {}
        for e in events:
            if isinstance(e, dict):
                c = str(e.get("cat", "?"))
                cats[c] = cats.get(c, 0) + 1
        prof_out["chrome_trace_cats"] = cats
        prof_out["chrome_trace_n"] = len(events)
        prof_out["chrome_trace_top_level_type"] = type(tr).__name__
        # a GPU kernel category on this stack?
        gpu_cats = {k: v for k, v in cats.items()
                    if any(s in k.lower() for s in ("kernel", "gpu", "memcpy", "hip"))}
        prof_out["gpu_activity_categories"] = gpu_cats
        prof_out["gpu_activity_supported"] = any(gpu_cats.values())
        os.remove(tr_path)  # probe only; the real traces are collected per backend
    except Exception as e:  # noqa: BLE001
        prof_out["error"] = repr(e)
        prof_out["gpu_activity_supported"] = False
    out["torch_profiler"] = prof_out

    jdump(out, os.path.join(PUB, "profiling", "profiler_environment.json"))
    print(json.dumps({k: out[k] for k in
                      ("torch", "hip", "gpu", "tools_on_path")}, indent=1), flush=True)
    print("PROFILER VERDICT gpu_activity_supported =",
          out["torch_profiler"].get("gpu_activity_supported"), flush=True)
    return 0


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["capability", "phases", "trace"])
    args = ap.parse_args()
    if args.cmd == "capability":
        code = cmd_capability()
    else:
        import collect_profiling_workload as wl  # heavy imports only when needed
        code = wl.run(args.cmd, PUB, REPO)
    return code


if __name__ == "__main__":
    code = main()
    os._exit(code)      # this platform can hang in interpreter teardown after HIP-graph work
