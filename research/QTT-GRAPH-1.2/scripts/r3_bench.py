#!/usr/bin/env python
"""r3_bench.py - QTT-GRAPH-1.2 / R3-04 formal benchmark: ONE cold process, ONE backend, N generations.

Timing boundary (identical for every mode, taken from bench_h2h.run_one):
    torch.cuda.synchronize() -> torch.manual_seed(101) -> t0 -> generate() -> torch.cuda.synchronize() -> t1
No instrumentation is active during the timed interval except (a) the existing
speech_tokenizer.decode observer that only keeps a reference to the codes tensor and
(b) optionally a per-frame CUDA event mark (--events, reported separately, never mixed into
the formal wall time).

Hardware counters: Windows driver GPU-engine utilisation and dedicated-memory counters are
sampled by a typeperf child process for the whole run; GPU core clock / temperature / board
power are NOT exposed by any interface present on this host and are recorded as NOT_AVAILABLE.

Output: benchmarks/raw/bench_<backend>_<tag>.json
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION10)
sys.path.insert(0, os.path.join(MISSION10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "benchmarks", "raw"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "talker_graph": "F3",
         "full_graph": "F4"}


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


class GpuSampler:
    """typeperf sampling of the Windows GPU Engine counters (driver-reported utilisation)."""

    def __init__(self, out_csv, seconds=1800):
        self.out = out_csv
        self.proc = None
        self.seconds = seconds

    def start(self):
        try:
            self.proc = subprocess.Popen(
                ["typeperf", r"\GPU Engine(*)\Utilization Percentage",
                 r"\GPU Process Memory(*)\Dedicated Usage",
                 "-si", "1", "-sc", str(self.seconds), "-f", "CSV", "-o", self.out,
                 "-y"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return True
        except Exception as e:  # noqa: BLE001
            mark(f"gpu sampler unavailable: {e}")
            return False

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=10)
            except Exception:
                pass


def install_frame_marks(tts, backend, rows, use_events=False):
    import functools
    import torch
    from qtt.core import TalkerStepRunner
    tk = tts.model.talker
    if backend in ("full_graph", "talker_graph"):
        orig = torch.cuda.CUDAGraph.replay
        evs = []

        def replay(self, *a, **k):
            r = orig(self, *a, **k)
            rows.append(round(time.perf_counter() * 1e3, 3))
            if use_events:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                evs.append(e)
            return r
        torch.cuda.CUDAGraph.replay = replay
        return lambda: setattr(torch.cuda.CUDAGraph, "replay", orig)
    if backend == "static_eager":
        orig = TalkerStepRunner.step_eager

        def step_eager(self, *a, **k):
            r = orig(self, *a, **k)
            rows.append(round(time.perf_counter() * 1e3, 3))
            return r
        TalkerStepRunner.step_eager = step_eager
        return lambda: setattr(TalkerStepRunner, "step_eager", orig)
    orig_fwd = tk.forward

    @functools.wraps(orig_fwd)          # keeps the signature transformers validates model_kwargs against
    def fwd(*a, **k):
        r = orig_fwd(*a, **k)
        rows.append(round(time.perf_counter() * 1e3, 3))
        return r
    tk.forward = fwd
    return lambda: setattr(tk, "forward", orig_fwd)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(LABEL))
    ap.add_argument("--tag", required=True)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--warmup-frames", type=int, default=48)
    ap.add_argument("--events", action="store_true", help="record per-frame CUDA events (instrumented)")
    ap.add_argument("--no-sampler", action="store_true")
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    t_proc = time.perf_counter()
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
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    res = {"schema": "qtt-graph-1.2/bench/1.0", "experiment": "QTT-GRAPH-1.2-R3",
           "backend": a.backend, "label": LABEL[a.backend], "tag": a.tag, "pid": os.getpid(),
           "started_at": datetime.now().isoformat(timespec="seconds"), "note": a.note,
           "platform": str(plat), "load_s": load_s, "torch": torch.__version__,
           "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
           "workload": {"scenario": "vd_short", "seed": 101, "text_key": "casting_short_vd",
                        "instruct_key": "voice_description_v4_0", "dtype": "bfloat16",
                        "attn": "sdpa_math", "reps": a.reps, "warmup_frames": a.warmup_frames},
           "sampler": "NOT_STARTED", "warmup": None, "records": []}

    sampler = GpuSampler(os.path.join(OUT, f"gpu_{a.backend}_{a.tag}.csv"))
    if not a.no_sampler:
        res["sampler"] = "typeperf GPU Engine utilization + GPU Process Memory (started)" if sampler.start() else "UNAVAILABLE"
    try:
        # ---- warm-up policy: identical for every mode (one generation, 48 frames) ---- #
        tw = time.perf_counter()
        warm, _wav, _sr, _c = h2h.run_one(tts, "vd", text, 777, a.backend, rt=rt, instruct=instruct,
                                          max_new_tokens=a.warmup_frames)
        res["warmup"] = {"wall_s": warm["wall_s"], "frames": warm["frames"],
                         "elapsed_s": round(time.perf_counter() - tw, 2)}
        mark(f"WARMUP done wall={warm['wall_s']}s frames={warm['frames']}")
        if rt is not None:
            res["capture_ms"] = dict(rt.stats.get("capture_ms", {}))

        for i in range(a.reps):
            rows = []
            undo = install_frame_marks(tts, a.backend, rows, use_events=a.events)
            try:
                r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt,
                                                instruct=instruct)
            finally:
                undo()
            r.update({"rep": i, "frame_marks_n": len(rows)})
            # per-frame host intervals (ms) from the frame boundary marks
            if len(rows) > 1:
                d = np.diff(np.asarray(rows, dtype=float))
                r["frame_host_ms"] = {"n": int(d.size), "median": round(float(np.median(d)), 3),
                                      "mean": round(float(d.mean()), 3),
                                      "p95": round(float(np.percentile(d, 95)), 3),
                                      "min": round(float(d.min()), 3), "max": round(float(d.max()), 3)}
                if r["frame_marks_n"] >= r["frames"]:
                    steady = d[-r["frames"] + 1:] if len(d) >= r["frames"] - 1 else d
                    r["frame_host_ms_steady"] = {
                        "n": int(steady.size), "median": round(float(np.median(steady)), 3),
                        "p95": round(float(np.percentile(steady, 95)), 3)}
            if a.events:
                r["frame_marks_raw_ms"] = rows[:400]
            res["records"].append(r)
            mark(f"GEN {i}: wall={r['wall_s']}s frames={r['frames']} ms/frame={r['ms_per_frame']} "
                 f"codes={r['codes_sha256'][:16]} eos={r['eos_in_codes']} marks={len(rows)}")
        if rt is not None:
            res["runtime_stats"] = json.loads(json.dumps(rt.stats, default=str))
    finally:
        sampler.stop()

    res["gpu_sampler_csv"] = os.path.relpath(os.path.join(OUT, f"gpu_{a.backend}_{a.tag}.csv"), REPO)
    res["finished_at"] = datetime.now().isoformat(timespec="seconds")
    res["process_wall_s"] = round(time.perf_counter() - t_proc, 2)
    res["hw_metrics"] = {"gpu_core_clock": "NOT_AVAILABLE (no ADL/rocm-smi interface on this host)",
                         "gpu_temperature": "NOT_AVAILABLE (same)",
                         "gpu_board_power": "NOT_AVAILABLE (same)",
                         "gpu_engine_utilization": "typeperf \\GPU Engine(*)\\Utilization Percentage (1 s)",
                         "vram": "torch peak allocated/reserved + \\GPU Process Memory(*)\\Dedicated Usage"}
    p = os.path.join(OUT, f"bench_{a.backend}_{a.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1, default=str)
    mark(f"WROTE {os.path.relpath(p, REPO)}")
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
