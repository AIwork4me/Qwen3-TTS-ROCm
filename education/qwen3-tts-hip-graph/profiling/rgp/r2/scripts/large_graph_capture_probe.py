#!/usr/bin/env python
"""large_graph_capture_probe.py - QTT-GRAPH-1.1-RGP-R2 / R2-03.

Minimal, Qwen3-TTS-INDEPENDENT reproducer for the RGP dispatch-window
"capture never closes" failure on large HIP graphs.

Only PyTorch native lightweight elementwise ops are used. No model, no
transformers, no qtt code. Behaviour mirrors the qualified probe protocol of
QTT-GRAPH-1.1-RGP (rgp_probe.py):

  1. torch import + HIP init            (setup dispatches)
  2. graph construction / capture       (setup dispatches)
  3. SILENT window  (no GPU work)       -- RDP CLI arms its capture here
  4. STEADY phase   (replay or eager)   -- the window under test
  5. SETTLE window  (no GPU work)       -- a correct capture must close here
  6. hard exit (TerminateProcess)       -- ROCm DLL detach hangs on this box

Node accounting is reported with explicit provenance:
  QUERIED   -- hipGraphGetNodes / hipGraphNodeGetType / hipGraphGetEdges
  DERIVED   -- built from a counted op-per-step construction (never presented as
               an API query); the per-step op count is itself cross-checked
               against RGP dispatch counts at the smallest graph sizes.

Usage:
  python large_graph_capture_probe.py --nodes 1024 --pattern chain --iters 2000
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import signal
import sys
import time
from datetime import datetime

import torch

HERE = os.path.dirname(os.path.abspath(__file__))

# hipGraphNodeType (HIP 6.x/7.x enum order)
NODE_TYPES = {0: "Kernel", 1: "Memcpy", 2: "Memset", 3: "Host", 4: "Graph",
              5: "Empty", 6: "WaitEvent", 7: "EventRecord", 8: "ExtSemasSignal",
              9: "ExtSemasWait", 10: "MemAlloc", 11: "MemFree"}


def mark(msg):
    print("[%s] %s" % (datetime.now().isoformat(timespec="milliseconds"), msg), flush=True)


def hard_exit(code=0):
    sys.stdout.flush()
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGTERM)


# ---------------------------------------------------------------- HIP queries
def _load_hip():
    """Locate the HIP runtime DLL that PyTorch is actually using."""
    cands = []
    try:
        import torch as _t
        libdir = os.path.join(os.path.dirname(_t.__file__), "lib")
        if os.path.isdir(libdir):
            cands += [os.path.join(libdir, f) for f in os.listdir(libdir)
                      if f.lower().startswith("amdhip64") and f.lower().endswith(".dll")]
    except Exception:
        pass
    cands += [r"C:\Windows\System32\amdhip64_7.dll",
              r"C:\Windows\System32\amdhip64_6.dll",
              "amdhip64_7.dll", "amdhip64.dll", "amdhip64_6.dll"]
    for c in cands:
        try:
            return ctypes.WinDLL(c), c
        except Exception:
            continue
    return None, None


def graph_handle(g):
    """Return (handle, provenance) for a torch.cuda.CUDAGraph, or (None, why)."""
    for attr in ("raw_cuda_graph", "raw_hip_graph", "_graph"):
        try:
            v = getattr(g, attr)
            v = v() if callable(v) else v
            if isinstance(v, int) and v != 0:
                return v, "torch.cuda.CUDAGraph.%s" % attr
        except Exception:
            pass
    return None, "no public raw graph handle on this torch build"


def query_graph(handle):
    """hipGraphGetNodes + hipGraphNodeGetType + hipGraphGetEdges. Never fabricates."""
    hip, name = _load_hip()
    if hip is None:
        return {"ok": False, "reason": "HIP runtime DLL not loadable"}
    out = {"ok": False, "hip_dll": name}
    try:
        # explicit 64-bit signatures: ctypes would otherwise pass a 32-bit int
        hip.hipGraphGetNodes.argtypes = [ctypes.c_void_p,
                                         ctypes.POINTER(ctypes.c_void_p),
                                         ctypes.POINTER(ctypes.c_size_t)]
        hip.hipGraphGetNodes.restype = ctypes.c_int
        hip.hipGraphNodeGetType.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int)]
        hip.hipGraphNodeGetType.restype = ctypes.c_int
        n = ctypes.c_size_t(0)
        rc = hip.hipGraphGetNodes(ctypes.c_void_p(handle), None, ctypes.byref(n))
        out["get_nodes_rc_first"] = rc
        if rc != 0:
            out["reason"] = "hipGraphGetNodes rc=%d" % rc
            return out
        cnt = n.value
        arr = (ctypes.c_void_p * cnt)()
        rc = hip.hipGraphGetNodes(ctypes.c_void_p(handle), arr, ctypes.byref(n))
        out["get_nodes_rc"] = rc
        if rc != 0:
            out["reason"] = "hipGraphGetNodes(fill) rc=%d" % rc
            return out
        hist = {}
        for i in range(cnt):
            t = ctypes.c_int(0)
            rc2 = hip.hipGraphNodeGetType(ctypes.c_void_p(arr[i]), ctypes.byref(t))
            key = NODE_TYPES.get(t.value, "type_%d" % t.value) if rc2 == 0 else "unknown"
            hist[key] = hist.get(key, 0) + 1
        out.update({"ok": True, "num_nodes": cnt, "node_type_histogram": hist})
        try:
            ne = ctypes.c_size_t(0)
            hip.hipGraphGetEdges.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p),
                                             ctypes.POINTER(ctypes.c_void_p),
                                             ctypes.POINTER(ctypes.c_size_t)]
            hip.hipGraphGetEdges.restype = ctypes.c_int
            rc3 = hip.hipGraphGetEdges(ctypes.c_void_p(handle), None, None, ctypes.byref(ne))
            if rc3 == 0:
                out["num_edges"] = ne.value
        except Exception:
            pass
    except Exception as e:
        out["reason"] = "%s: %s" % (type(e).__name__, e)
    return out


# ---------------------------------------------------------------- workload
def build_step(x, kind):
    """One dependent micro-op -> exactly one kernel launch (1 graph node)."""
    if kind == "add":
        return x.add_(1.0)
    return x.mul_(1.0001)


def make_graph(nodes, pattern, kind, memcpy_every=0):
    """Capture a HIP graph with the requested number of kernel nodes.

    chain: one dependent elementwise op per node (long serial dependency path,
           the structure a per-frame decode graph actually has).
    wide : one in-place op on each row of a (nodes, 256) tensor -> same node
           count but almost no inter-node dependency, used to separate
           "node count" from "dependency depth".
    """
    dev = torch.device("cuda")
    x = torch.ones(1, 256, device=dev, dtype=torch.float32)
    big = torch.ones(nodes, 256, device=dev, dtype=torch.float32) if pattern == "wide" else None
    host_src = torch.zeros(1, 256, dtype=torch.float32, pin_memory=True)

    def body(t):
        if pattern == "chain":
            for i in range(nodes):
                t = build_step(t, kind)
                # optional H2D memcpy nodes: changes graph NODE COMPOSITION without
                # changing the kernel-node count, mimicking real model graphs that
                # interleave copies with compute.
                if memcpy_every and (i + 1) % memcpy_every == 0:
                    t[0:1].copy_(host_src)
            return t
        for i in range(nodes):
            build_step(big[i], kind)
        return t

    # warm-up outside capture (allocator + kernel module init)
    w = x.clone()
    for _ in range(2):
        body(w.clone())
    torch.cuda.synchronize()
    static_in = x.clone()
    # keep_graph=True is required for torch to expose the real hipGraph_t
    g = torch.cuda.CUDAGraph(keep_graph=True)
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            body(static_in.clone())
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        static_out = body(static_in)
    torch.cuda.synchronize()
    return g, static_in, static_out, x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nodes", type=int, required=True, help="kernel nodes per replay (target)")
    ap.add_argument("--pattern", choices=["chain", "wide"], default="chain")
    ap.add_argument("--kind", choices=["add", "mul"], default="add")
    ap.add_argument("--iters", type=int, default=0, help="replay iterations (0 = use --duration)")
    ap.add_argument("--duration", type=float, default=20.0, help="steady seconds if --iters 0")
    ap.add_argument("--sync-every", type=int, default=0, help="0 = continuous replay (no per-iter sync)")
    ap.add_argument("--silent", type=float, default=30.0)
    ap.add_argument("--settle", type=float, default=15.0)
    ap.add_argument("--memcpy-every", type=int, default=0,
                    help="insert one H2D memcpy node every K kernel nodes (0 = none)")
    ap.add_argument("--vram-limit-gb", type=float, default=18.0)
    ap.add_argument("--out", default="")
    a = ap.parse_args()

    mark("BEGIN nodes=%d pattern=%s kind=%s torch=%s hip=%s gpu=%s pid=%d"
         % (a.nodes, a.pattern, a.kind, torch.__version__, torch.version.hip,
            torch.cuda.get_device_name(0), os.getpid()))
    p = torch.cuda.get_device_properties(0)
    rec = {"schema": "qtt-rgp-r2/large-graph-probe/1.0",
           "started_at": datetime.now().isoformat(timespec="seconds"),
           "pid": os.getpid(), "target_nodes": a.nodes, "pattern": a.pattern,
           "kind": a.kind, "sync_every": a.sync_every, "memcpy_every": a.memcpy_every,
           "gpu": p.name, "mp_count": p.multi_processor_count,
           "total_mem_gb": round(p.total_memory / 2 ** 30, 2),
           "torch": torch.__version__, "hip": torch.version.hip}

    free, total = torch.cuda.mem_get_info()
    rec["free_vram_gb_at_start"] = round(free / 2 ** 30, 2)
    if free / 2 ** 30 < a.vram_limit_gb:
        mark("VRAM_GUARD free=%.2f GB < limit %.2f GB -> abort" % (free / 2 ** 30, a.vram_limit_gb))
        rec["aborted"] = "vram_guard"
        print(json.dumps(rec))
        hard_exit(3)

    t0 = time.perf_counter()
    g, static_in, static_out, x = make_graph(a.nodes, a.pattern, a.kind, a.memcpy_every)
    rec["capture_s"] = round(time.perf_counter() - t0, 3)
    torch.cuda.synchronize()
    mark("GRAPH_CAPTURED capture_s=%.2f" % rec["capture_s"])

    h, prov = graph_handle(g)
    rec["handle_provenance"] = prov
    if h is not None:
        q = query_graph(h)
        rec["hip_query"] = q
        mark("HIP_QUERY ok=%s nodes=%s types=%s edges=%s"
             % (q.get("ok"), q.get("num_nodes"), q.get("node_type_histogram"), q.get("num_edges")))
    else:
        rec["hip_query"] = {"ok": False, "reason": prov}
        mark("HIP_QUERY unavailable: %s" % prov)
    # structural lower bound: one dependent elementwise op per requested node
    rec["derived_nodes_per_replay"] = a.nodes
    rec["node_count_provenance"] = ("QUERIED" if rec["hip_query"].get("ok") else "DERIVED")

    # single replay timing (isolated, outside the capture window)
    torch.cuda.synchronize()
    tr = []
    for _ in range(5):
        t = time.perf_counter()
        g.replay()
        torch.cuda.synchronize()
        tr.append((time.perf_counter() - t) * 1e3)
    rec["replay_ms_samples"] = [round(x, 3) for x in tr]
    rec["replay_ms_median"] = round(sorted(tr)[len(tr) // 2], 3)
    mark("REPLAY_MS median=%.3f" % rec["replay_ms_median"])

    rec["phase_markers"] = {}
    mark("SILENT_WINDOW_BEGIN (%.0f s)" % a.silent)
    time.sleep(a.silent)

    mark("STEADY_BEGIN replays")
    rec["phase_markers"]["steady_begin"] = datetime.now().isoformat(timespec="milliseconds")
    n_done = 0
    t_start = time.perf_counter()
    if a.iters > 0:
        t_end = None
    else:
        t_end = t_start + a.duration
    while True:
        g.replay()
        n_done += 1
        if a.sync_every and (n_done % a.sync_every == 0):
            torch.cuda.synchronize()
        if t_end is not None and time.perf_counter() >= t_end:
            break
        if a.iters > 0 and n_done >= a.iters:
            break
    torch.cuda.synchronize()
    steady_s = time.perf_counter() - t_start
    rec["replays"] = n_done
    rec["steady_s"] = round(steady_s, 3)
    rec["replay_ms_measured"] = round(steady_s * 1e3 / n_done, 4) if n_done else None
    mark("STEADY_END replays=%d steady_s=%.2f ms_per_replay=%.3f"
         % (n_done, steady_s, rec["replay_ms_measured"] or 0))
    rec["phase_markers"]["steady_end"] = datetime.now().isoformat(timespec="milliseconds")
    rec["estimated_dispatches_in_steady"] = n_done * (rec["hip_query"].get("num_nodes") or a.nodes)

    mark("SETTLE_WINDOW_BEGIN (%.0f s)" % a.settle)
    time.sleep(a.settle)
    rec["phase_markers"]["settle_begin"] = datetime.now().isoformat(timespec="milliseconds")
    mark("DONE")

    out = a.out or os.path.join(HERE, "..", "logs", "probe_nodes_%d_%s.json" % (a.nodes, a.pattern))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
    mark("WROTE %s" % out)
    hard_exit(0)


if __name__ == "__main__":
    main()