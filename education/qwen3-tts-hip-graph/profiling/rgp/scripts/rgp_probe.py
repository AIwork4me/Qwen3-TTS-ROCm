#!/usr/bin/env python
"""rgp_probe.py — RGP01 minimal HIP profiling probe (eager vs HIP graph).

Structure (both modes):
  1. torch import + HIP init          (GPU dispatches: setup only)
  2. [graph mode] graph capture       (GPU dispatches: setup only)
  3. SILENT window (30 s, no GPU work) — RDP CLI auto-capture arms here
  4. STEADY phase — eager loop or replay loop, ~20 s continuous dispatches
  5. settle window (15 s, no GPU work) — capture must close here
  6. hard exit (TerminateProcess; ROCm DLL detach hangs on this box otherwise)

Every phase transition prints an ISO wallclock marker so the .rgp capture
window can be mapped to the phase it covers. Per-iteration timestamps go to
probe_timing_<mode>.json next to this script's log.
"""
import json
import os
import signal
import sys
import time
from datetime import datetime

import torch

MODE = sys.argv[1] if len(sys.argv) > 1 else "eager"
assert MODE in ("eager", "graph"), f"bad mode: {MODE}"
HERE = os.path.dirname(os.path.abspath(__file__))


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


def hard_exit(code):
    sys.stdout.flush()
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGTERM)  # TerminateProcess: skips ROCm DLL detach hang


def tiny_chain(x):
    """~300 microsecond-scale micro-ops (PR #7 minimal_hip_graph_demo pattern)."""
    for _ in range(100):
        x = x * 1.0001
        x = x + 0.0001
        x = torch.rsqrt(x.abs().mean(-1, keepdim=True) + 1e-6) * x
    return x


def main():
    dev = torch.device("cuda")
    mark(f"BEGIN torch={torch.__version__} hip={torch.version.hip} gpu={torch.cuda.get_device_name(0)} mode={MODE}")
    x = torch.ones(1, 64, device=dev, dtype=torch.bfloat16)
    timing = {"mode": MODE, "iterations": [], "phase_markers": {}}

    if MODE == "graph":
        out_eager = tiny_chain(x.clone())
        torch.cuda.synchronize()
        static_in = x.clone()
        static_out = torch.zeros_like(out_eager)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                static_out.copy_(tiny_chain(static_in))
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        with torch.cuda.graph(g):
            static_out.copy_(tiny_chain(static_in))
        g.replay()
        torch.cuda.synchronize()
        ok = torch.allclose(static_out.float(), out_eager.float(), atol=1e-2)
        mark(f"GRAPH_CAPTURE_DONE sanity_allclose={ok}")
        timing["graph_capture_sanity"] = bool(ok)

    # ---- SILENT window: no GPU work; RDP CLI arms its capture here ----
    mark("SILENT_WINDOW_BEGIN (30 s)")
    time.sleep(30)
    timing["phase_markers"]["silent_begin"] = datetime.now().isoformat(timespec="milliseconds")

    mark("STEADY_BEGIN (eager loop)" if MODE == "eager" else "STEADY_BEGIN (replay loop)")
    timing["phase_markers"]["steady_begin"] = datetime.now().isoformat(timespec="milliseconds")
    t_end = time.perf_counter() + 20.0
    it = 0
    while time.perf_counter() < t_end:
        t0 = time.perf_counter()
        if MODE == "eager":
            tiny_chain(x)
        else:
            static_in.copy_(x)
            g.replay()
        torch.cuda.synchronize()
        timing["iterations"].append({"i": it, "t": datetime.now().isoformat(timespec="milliseconds"),
                                     "ms": round((time.perf_counter() - t0) * 1e3, 3)})
        it += 1
    mark(f"STEADY_END iters={it}")
    timing["phase_markers"]["steady_end"] = datetime.now().isoformat(timespec="milliseconds")
    timing["n_iterations"] = it

    # ---- settle window: pending capture must close here ----
    mark("SETTLE_WINDOW_BEGIN (15 s)")
    time.sleep(15)
    timing["phase_markers"]["settle_begin"] = datetime.now().isoformat(timespec="milliseconds")
    mark("DONE")

    with open(os.path.join(HERE, f"probe_timing_{MODE}.json"), "w") as f:
        json.dump(timing, f, indent=1)
    hard_exit(0)


if __name__ == "__main__":
    main()
