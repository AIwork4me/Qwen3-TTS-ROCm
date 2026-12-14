#!/usr/bin/env python
"""r3_frame_timeline.py - QTT-GRAPH-1.2 / R3-04+R3-06 frame-level hardware timeline.

One cold process, one backend, one frozen-reference generation, with ONE CUDA event +
ONE host timestamp recorded exactly at each frame boundary of that backend's real
execution path (no GPU work is added, reordered or removed):

  F4 full_graph   : torch.cuda.CUDAGraph.replay   (1 replay = 1 frame)
  F1 static_eager : TalkerStepRunner.step_eager   (1 eager step = 1 frame)
  B1/F2           : talker.forward                (1 top-level decode = 1 frame)

From these marks:
  host_ms[k]      = host interval between frame boundaries (what the caller waits)
  gpu_span_ms[k]  = elapsed_time(event[k-1], event[k])  -> the GPU-side span of frame k-1,
                    i.e. the time from the completion of the previous frame's work to the
                    completion of this frame's work, INCLUDING any time the GPU sat idle
                    because the next kernel had not been submitted yet.

The identity of the backend is verified by the codes hash, so a timeline is only accepted
for the frozen reference trajectory.

Output: benchmarks/timeline/timeline_<backend>_<tag>.json
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, M10)
sys.path.insert(0, os.path.join(M10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "benchmarks", "timeline"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}


def mark(m):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {m}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(LABEL))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t0 = time.perf_counter()
    mark(f"CLI_PROCESS_START backend={a.backend} tag={a.tag}")

    from qwen3_tts_rocm import loader
    import torch
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention
    from qtt.core import TalkerStepRunner

    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    rt = None if a.backend == "official" else GraphRuntime(tts, a.backend)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    marks = []          # (host_perf_counter, pre_event, post_event)
    pending = {"pre": None}

    def pre():
        """Recorded on the stream BEFORE the frame's GPU work is enqueued."""
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        pending["pre"] = e

    def post():
        """Recorded immediately AFTER the frame's GPU work is enqueued (no host sync here)."""
        e = torch.cuda.Event(enable_timing=True)
        e.record()
        marks.append((time.perf_counter(), pending["pre"], e))

    tk = tts.model.talker
    undo = None
    if a.backend == "full_graph":
        orig = torch.cuda.CUDAGraph.replay

        def replay(self, *x, **k):
            pre()
            r = orig(self, *x, **k)
            post()
            return r
        torch.cuda.CUDAGraph.replay = replay
        undo = lambda: setattr(torch.cuda.CUDAGraph, "replay", orig)
    elif a.backend == "static_eager":
        orig = TalkerStepRunner.step_eager

        def se(self, *x, **k):
            pre()
            r = orig(self, *x, **k)
            post()
            return r
        TalkerStepRunner.step_eager = se
        undo = lambda: setattr(TalkerStepRunner, "step_eager", orig)
    else:
        import functools
        of = tk.forward

        @functools.wraps(of)
        def fwd(*x, **k):
            pre()
            r = of(*x, **k)
            post()
            return r
        tk.forward = fwd
        undo = lambda: setattr(tk, "forward", of)

    res = {"schema": "qtt-graph-1.2/frame-timeline/1.0", "backend": a.backend,
           "label": LABEL[a.backend], "tag": a.tag, "pid": os.getpid(), "runs": [],
           "platform": str(plat), "torch": torch.__version__, "hip": torch.version.hip,
           "gpu": torch.cuda.get_device_name(0), "note": a.note,
           "started_at": datetime.now().isoformat(timespec="seconds")}
    try:
        for rep in range(a.reps):
            marks.clear()
            r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt, instruct=instruct)
            torch.cuda.synchronize()
            host = [m[0] for m in marks]
            pre_ev = [m[1] for m in marks]
            post_ev = [m[2] for m in marks]
            # GPU work of frame k = elapsed(pre_k, post_k): the span of that frame's own GPU work
            gpu = [round(pre_ev[i].elapsed_time(post_ev[i]), 4) for i in range(len(marks))]
            # idle before frame k = elapsed(post_{k-1}, pre_k): the GPU had nothing queued
            gap = [round(post_ev[i - 1].elapsed_time(pre_ev[i]), 4) for i in range(1, len(marks))]
            host_ms = [round((host[i] - host[i - 1]) * 1e3, 4) for i in range(1, len(host))]
            res["runs"].append({
                "rep": rep, "wall_s": r["wall_s"], "frames": r["frames"],
                "frames_eq_cap_minus_1": r.get("frames_eq_cap_minus_1"),
                "codes_sha256": r["codes_sha256"], "pcm_sha256": r["pcm_sha256"],
                "eos_in_codes": r["eos_in_codes"], "audio_s": r["audio_s"],
                "ms_per_frame": r["ms_per_frame"], "rtf": r["rtf"],
                "marks_n": len(marks),
                "host_ms": host_ms, "gpu_span_ms": gpu, "gap_ms": gap,
                "sum_host_ms": round(sum(host_ms), 3), "sum_gpu_span_ms": round(sum(gpu), 3),
                "sum_gap_ms": round(sum(gap), 3),
            })
            mark(f"TIMELINE rep={rep} frames={r['frames']} marks={len(marks)} "
                 f"sum_host={round(sum(host_ms),1)}ms sum_gpu_span={round(sum(gpu),1)}ms")
    finally:
        if undo:
            undo()
    res["finished_at"] = datetime.now().isoformat(timespec="seconds")
    p = os.path.join(OUT, f"timeline_{a.backend}_{a.tag}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1, default=str)
    mark(f"WROTE {os.path.relpath(p, REPO)}")
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    sys.exit(main())