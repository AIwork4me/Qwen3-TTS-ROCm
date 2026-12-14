#!/usr/bin/env python
"""r3_capture_target.py - QTT-GRAPH-1.2 / R3-02 real-model capture target.

One cold process, one backend, ONE frozen-reference generation, wrapped in the launch
barrier the capture controller releases. It reports the marks the controller cannot see
(MODEL_READY, GENERATION_START/END), the per-frame host timeline (frame-boundary marks on
the real execution path for that backend), and the output identity (codes/pcm sha256,
frames, EOS) so a captured run can be proven to be the same computation as the reference.

Frame-boundary instrumentation is a host-side timestamp + an optional CUDA event, taken at
the real frame boundary of the backend; it does not reorder, add or remove GPU work.

  F4 full_graph : torch.cuda.CUDAGraph.replay  (1 replay == 1 frame, predictor inside)
  F1 static_eager: TalkerStepRunner.step_eager (1 eager step == 1 frame)
  B1/F2          : talker.forward              (1 top-level decode == 1 frame)

Usage:
  python r3_capture_target.py --backend full_graph --tag c01 --ready-file ... --go-file ...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION10)
sys.path.insert(0, os.path.join(MISSION10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "capture"))
BACKENDS = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


class Ticker:
    """Per-frame host timeline. Records (channel, index, t_rel_ms, optional cuda event)."""

    def __init__(self, t0):
        self.t0 = t0
        self.rows = []
        self.count = {}
        self.events = []

    def tick(self, channel):
        i = self.count.get(channel, 0)
        self.count[channel] = i + 1
        self.rows.append((channel, i, round((time.perf_counter() - self.t0) * 1e3, 3)))
        return i

    def dump(self):
        return [{"channel": c, "i": i, "t_rel_ms": t} for c, i, t in self.rows]


def install_ticker(tts, backend, ticker, use_events=False):
    import torch
    from qtt.core import TalkerStepRunner

    tk = tts.model.talker
    if backend == "full_graph":
        orig = torch.cuda.CUDAGraph.replay
        evs = []

        def replay(self, *a, **k):
            r = orig(self, *a, **k)
            i = ticker.tick("f4_graph_replay")
            if use_events:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                evs.append((i, e))
            return r

        torch.cuda.CUDAGraph.replay = replay
        return lambda: (setattr(torch.cuda.CUDAGraph, "replay", orig), ticker.dump(),
                        [{"i": i, "ms": evs[j - 1][1].elapsed_time(evs[j][1])} if j else None
                         for j, (i, _) in enumerate(evs)])[1]
    if backend == "static_eager":
        orig = TalkerStepRunner.step_eager

        def step_eager(self, *a, **k):
            r = orig(self, *a, **k)
            ticker.tick("f1_eager_step")
            return r

        TalkerStepRunner.step_eager = step_eager
        return lambda: (setattr(TalkerStepRunner, "step_eager", orig), ticker.dump())[1]
    # B1 / F2: one top-level talker decode per frame
    import functools
    orig_fwd = tk.forward

    @functools.wraps(orig_fwd)
    def fwd(*a, **k):
        r = orig_fwd(*a, **k)
        ticker.tick("talker_forward")
        return r

    tk.forward = fwd
    return lambda: (setattr(tk, "forward", orig_fwd), ticker.dump())[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--tag", default="c01")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--go-file", default="")
    ap.add_argument("--go-timeout-s", type=float, default=180.0)
    ap.add_argument("--exit-on-barrier-timeout", action="store_true",
                    help="negative control: exit instead of generating if GO never arrives")
    ap.add_argument("--note", default="")
    ap.add_argument("--max-new-tokens", type=int, default=None)
    ap.add_argument("--events", action="store_true", help="also record a CUDA event per frame")
    ap.add_argument("--dump", action="store_true")
    a = ap.parse_args()

    t0 = time.perf_counter()
    mark(f"CLI_PROCESS_START backend={a.backend} tag={a.tag} pid={os.getpid()}")

    from qwen3_tts_rocm import loader
    import numpy as np
    import torch
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention

    t_load = time.perf_counter()
    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    load_s = round(time.perf_counter() - t_load, 2)
    mark(f"MODEL_LOADED load_s={load_s}")

    rt = None if a.backend == "official" else GraphRuntime(tts, a.backend)
    ticker = Ticker(time.perf_counter())
    finish = install_ticker(tts, a.backend, ticker, use_events=a.events)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    res = {"schema": "qtt-graph-1.2/capture-target/1.0", "backend": a.backend,
           "label": BACKENDS[a.backend], "tag": a.tag, "pid": os.getpid(),
           "started_at": datetime.now().isoformat(timespec="seconds"), "note": a.note,
           "platform": str(plat), "load_s": load_s, "torch": torch.__version__,
           "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
           "workload": {"scenario": "vd_short", "seed": 101, "text_key": "casting_short_vd",
                        "instruct_key": "voice_description_v4_0", "dtype": "bfloat16",
                        "attn": "sdpa_math", "max_new_tokens": a.max_new_tokens or "official default"},
           "sealed_ref": {"expect_backend_consistency": "all four backends -> 7de7a0ea73da..., 227 frames, no EOS"}}

    if a.ready_file:
        os.makedirs(os.path.dirname(os.path.abspath(a.ready_file)), exist_ok=True)
        with open(a.ready_file, "w", encoding="utf-8") as f:
            json.dump({"pid": os.getpid(), "t": time.time(), "backend": a.backend}, f)
        res["model_ready_local_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
        mark(f"MODEL_READY ready_file={a.ready_file} -> waiting for go_file={a.go_file!r}")
        t_wait = time.perf_counter()
        deadline = time.monotonic() + a.go_timeout_s
        while a.go_file and not os.path.exists(a.go_file):
            if time.monotonic() > deadline:
                res["barrier_timeout"] = True
                mark("BARRIER_TIMEOUT")
                break
            time.sleep(0.002)
        res["barrier_wait_ms"] = round((time.perf_counter() - t_wait) * 1e3, 1)
        if res.get("barrier_timeout") and a.exit_on_barrier_timeout:
            mark("BARRIER_TIMEOUT -> exiting without generating (negative control)")
            os.makedirs(OUT, exist_ok=True)
            with open(os.path.join(OUT, f"target_{a.backend}_{a.tag}.json"), "w", encoding="utf-8") as f:
                json.dump(res, f, indent=1, default=str)
            sys.stdout.flush(); sys.stderr.flush(); os._exit(3)
        if not res.get("barrier_timeout"):
            mark("GENERATION_START (barrier released)")

    res["generation_start_local_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    mark("GENERATION_START")
    r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt, instruct=instruct,
                                    max_new_tokens=a.max_new_tokens)
    mark(f"GENERATION_END wall_s={r['wall_s']}")
    res["generation_end_local_ms"] = round((time.perf_counter() - t0) * 1e3, 1)
    frames = finish()
    res["frames_host"] = frames
    res["record"] = r
    res["codes_dtype"] = str(codes.dtype)
    res["codes_shape"] = list(codes.shape)
    res["eos_positions"] = [int(x) for x in np.nonzero(codes[:, 0].cpu().numpy() == 2150)[0].tolist()]
    res["frames_eq_cap_minus_1"] = bool(r["frames"] == int(r["max_new_tokens_effective"]) - 1)
    if a.dump:
        os.makedirs(os.path.join(OUT, "runs"), exist_ok=True)
        np.save(os.path.join(OUT, "runs", f"{a.backend}_{a.tag}_codes.npy"),
                codes.contiguous().cpu().numpy())
    if rt is not None:
        res["runtime_stats"] = json.loads(json.dumps(rt.stats, default=str))
    res["finished_at"] = datetime.now().isoformat(timespec="seconds")
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"target_{a.backend}_{a.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    mark(f"WROTE {os.path.relpath(p, REPO)} frames={r['frames']} codes={r['codes_sha256'][:16]} "
         f"frames_host={len(frames)}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
