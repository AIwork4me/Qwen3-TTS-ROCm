#!/usr/bin/env python
"""r3_structure.py - QTT-GRAPH-1.2 / R3-05 structural equivalence evidence.

Sub-commands
  graphnodes : build the F4 fused step graph exactly as the runtime does, but with
               keep_graph=True, then query the REAL hipGraph_t through ctypes:
               hipGraphGetNodes / hipGraphNodeGetType / hipKernelNodeGetParams.
               -> kernel/memcpy/memset node counts and the launch geometry signature of
               every kernel node.  This is the physical dispatch set of ONE F4 replay.
  cpuops     : run a short generation of one backend under torch.autograd.profiler
               (CPU activities only - kineto is not available in this Windows ROCm build),
               and report ATen/CPU op counts and CPU time per generated frame.

Both are read-only diagnostics; they do not modify the model, the sampling or the graphs.
"""
from __future__ import annotations

import argparse
import ctypes
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, M10)
sys.path.insert(0, os.path.join(M10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "kernel_sequence"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}

HIP_NODE_TYPES = {0: "kernel", 1: "memcpy", 2: "memset", 3: "host", 4: "graph",
                  5: "empty", 6: "wait_event", 7: "event_record", 8: "ext_semaphore",
                  9: "mem_alloc", 10: "mem_free", 11: "batch_mem_op"}


class HipKernelNodeParams(ctypes.Structure):
    _fields_ = [("func", ctypes.c_void_p), ("gridDim", ctypes.c_uint * 3),
                ("blockDim", ctypes.c_uint * 3), ("sharedMemBytes", ctypes.c_uint),
                ("kernelParams", ctypes.c_void_p), ("extra", ctypes.c_void_p)]


def hip_graph_nodes(handle: int):
    hip = ctypes.CDLL("amdhip64_7.dll") if os.name == "nt" else ctypes.CDLL("libamdhip64.so")
    n = ctypes.c_size_t(0)
    rc = hip.hipGraphGetNodes(ctypes.c_void_p(handle), None, ctypes.byref(n))
    if rc != 0:
        return {"error": f"hipGraphGetNodes rc={rc}"}
    arr = (ctypes.c_void_p * n.value)()
    rc = hip.hipGraphGetNodes(ctypes.c_void_p(handle), arr, ctypes.byref(n))
    if rc != 0:
        return {"error": f"hipGraphGetNodes(2) rc={rc}"}
    types = Counter()
    geoms = Counter()
    kernel_nodes = 0
    for i in range(n.value):
        t = ctypes.c_int(-1)
        hip.hipGraphNodeGetType(ctypes.c_void_p(arr[i]), ctypes.byref(t))
        name = HIP_NODE_TYPES.get(t.value, f"unknown({t.value})")
        types[name] += 1
        if t.value == 0:
            kernel_nodes += 1
            p = HipKernelNodeParams()
            try:
                fn = hip.hipGraphKernelNodeGetParams
            except AttributeError:
                fn = None
            if fn is not None and fn(ctypes.c_void_p(arr[i]), ctypes.byref(p)) == 0:
                g = tuple(p.gridDim)
                b = tuple(p.blockDim)
                geoms[f"grid={g[0]}x{g[1]}x{g[2]};block={b[0]}x{b[1]}x{b[2]}"] += 1
    return {"nodes": n.value, "types": dict(types), "kernel_nodes": kernel_nodes,
            "geometry_histogram": dict(geoms.most_common(40)),
            "distinct_geometries": len(geoms)}


def cmd_graphnodes(a):
    import torch
    from qwen3_tts_rocm import loader
    import bench_b0 as b0
    from qtt import ensure_runnable_attention
    from qtt.core import PredictorRunner, TalkerStepRunner

    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    tk = tts.model.talker
    cap = a.bucket

    # exactly the objects GraphRuntime builds for full_graph (see core.py _loop/_runner)
    pred = PredictorRunner(tk.code_predictor, {
        "max_new_tokens": tk.config.num_code_groups - 1, "do_sample": True,
        "top_p": 1.0, "top_k": 50, "temperature": 0.9,
        "output_hidden_states": True, "return_dict_in_generate": True})
    runner = TalkerStepRunner(tk, cap, pred, attn="official")
    runner.begin(1, torch.zeros(1, 1, tk.config.hidden_size, device="cuda", dtype=tk.dtype),
                 torch.zeros(1, 1, dtype=torch.long, device="cuda"),
                 torch.zeros(1, 4, tk.config.hidden_size, device="cuda", dtype=tk.dtype),
                 torch.zeros(tk.config.hidden_size, device="cuda", dtype=tk.dtype), rows=1)

    # warm up on a side stream (same protocol as qtt.capture_graph), then capture keeping the graph
    from qtt.core import fresh_dynamic_cache
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            runner._pcache = fresh_dynamic_cache(pred.n_layers, runner.dev, runner.dtype)
            runner.step()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    runner._pcache = fresh_dynamic_cache(pred.n_layers, runner.dev, runner.dtype)
    g = torch.cuda.CUDAGraph(keep_graph=True)
    t0 = time.perf_counter()
    with torch.cuda.graph(g):
        runner.step()
    torch.cuda.synchronize()
    cap_ms = round((time.perf_counter() - t0) * 1e3, 1)
    h = int(g.raw_cuda_graph())
    res = {"schema": "qtt-graph-1.2/graph-nodes/1.0", "backend": "full_graph", "label": "F4",
           "bucket": cap, "raw_graph_handle": h, "capture_ms_incl_warmup": cap_ms,
           "platform": str(plat), "torch": torch.__version__, "hip": torch.version.hip,
           "gpu": torch.cuda.get_device_name(0),
           "generated_at": datetime.now().isoformat(timespec="seconds"),
           "note": ("the F4 step graph is rebuilt here through the same TalkerStepRunner.step "
                    "code path with keep_graph=True so the raw hipGraph_t can be queried; "
                    "production captures are identical in structure but consolidated"),
           "graph": hip_graph_nodes(h)}
    # replay timing for context
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(11)]
    for i in range(11):
        ev[i].record()
        g.replay()
    torch.cuda.synchronize()
    ds = [ev[i].elapsed_time(ev[i + 1]) for i in range(10)]
    res["replay_ms"] = {"median": round(sorted(ds)[5], 3),
                        "min": round(min(ds), 3), "max": round(max(ds), 3), "raw": [round(x, 3) for x in ds]}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, "graph_nodes_f4.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1)[:4000])


def cmd_cpuops(a):
    import torch
    from qwen3_tts_rocm import loader
    import bench_h2h as h2h
    import bench_b0 as b0
    from qtt import GraphRuntime, ensure_runnable_attention

    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    rt = None if a.backend == "official" else GraphRuntime(tts, a.backend)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    # warm-up so graph capture does not pollute the profile
    h2h.run_one(tts, "vd", text, 777, a.backend, rt=rt, instruct=instruct, max_new_tokens=24)
    with torch.autograd.profiler.profile(use_device="cpu", record_shapes=False) as prof:
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt, instruct=instruct,
                                        max_new_tokens=a.max_new_tokens)
    frames = r["frames"]
    ev = prof.key_averages()
    ops = [(e.key, e.count, e.cpu_time_total) for e in ev if e.count > 0]
    total_cpu_us = sum(e.cpu_time_total for e in ev)
    aten = [(k, c, t) for (k, c, t) in ops if k.startswith("aten::")]
    top = sorted(ops, key=lambda x: -x[2])[:25]
    res = {"schema": "qtt-graph-1.2/cpu-ops/1.0", "backend": a.backend, "label": LABEL[a.backend],
           "frames": frames, "wall_s": r["wall_s"], "max_new_tokens": a.max_new_tokens,
           "profile_total_cpu_ms": round(total_cpu_us / 1e3, 2),
           "cpu_ms_per_frame": round(total_cpu_us / 1e3 / frames, 3),
           "distinct_op_keys": len(ops),
           "total_op_calls": sum(c for _, c, _ in ops),
           "op_calls_per_frame": round(sum(c for _, c, _ in ops) / frames, 2),
           "aten_calls": sum(c for _, c, _ in aten),
           "aten_calls_per_frame": round(sum(c for _, c, _ in aten) / frames, 2),
           "aten_cpu_ms_per_frame": round(sum(t for _, _, t in aten) / 1e3 / frames, 3),
           "top_ops_by_cpu": [{"key": k, "count": c, "cpu_ms": round(t / 1e3, 2)} for k, c, t in top],
           "platform": str(plat), "torch": torch.__version__,
           "codes_sha256": r["codes_sha256"],
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"cpu_ops_{a.backend}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: res[k] for k in ("label", "frames", "wall_s", "profile_total_cpu_ms",
                                          "cpu_ms_per_frame", "total_op_calls",
                                          "op_calls_per_frame", "aten_calls_per_frame",
                                          "aten_cpu_ms_per_frame", "distinct_op_keys")}, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g1 = sub.add_parser("graphnodes")
    g1.add_argument("--bucket", type=int, default=256)
    g2 = sub.add_parser("cpuops")
    g2.add_argument("--backend", required=True, choices=sorted(LABEL))
    g2.add_argument("--max-new-tokens", type=int, default=12)
    a = ap.parse_args()
    {"graphnodes": cmd_graphnodes, "cpuops": cmd_cpuops}[a.cmd](a)


if __name__ == "__main__":
    main()
