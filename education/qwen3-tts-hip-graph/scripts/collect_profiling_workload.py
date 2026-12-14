#!/usr/bin/env python
"""Workload runner for PUB04 (phases + trace windows on B1/F1/F2/F4).

Frozen workload = formal vd_short seed 101 (VoiceDesign, F01 casting_short_vd text,
F01 V4.0 voice description, checkpoint-default sampling, BF16, natural EOS).
Graph backends use the sealed research runtime (`research/QTT-GRAPH-1.0/qtt`).

Backends and their per-frame observable:
  official      B1 official HF loops: talker.model.forward fires prefill + 1/frame;
                nested code_predictor.generate wall recorded per frame
  static_eager  F1: TalkerStepRunner.step_eager fires 1/frame (predictor not separable)
  pred_graph    F2: official talker loop (forward fires 1/frame) + 1 predictor-graph
                replay per frame (separable predictor wall)
  full_graph    F4: 1 fused-graph replay per frame (predictor+talker not separable)

Writes ONLY under education/qwen3-tts-hip-graph/profiling/. Never touches research/.
"""
from __future__ import annotations

import functools
import gzip
import hashlib
import json
import os
import shutil
import time

import numpy as np
import torch

PUB = None
REPO = None
CURRENT = {"obs": None, "annotate": False}     # active observer for runner-graph proxies


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def jdump(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps(obj, indent=1, ensure_ascii=False, default=str))
    print(f"written {path}", flush=True)


# --------------------------------------------------------------------------- #
class FrameObserver:
    """Per-frame / per-phase wall timestamps; drives the profiler trace window."""

    def __init__(self, trace_window=None, use_profiler=False):
        self.gen_start = None
        self.gen_end = None
        self.prefill_end = None
        self.frames = []              # [(start, end) perf_counter] per decode frame
        self.predictor_ms = []
        self.talker_ms = []
        self.replays = []             # perf_counter of each replay (in call order)
        self.fused_frames = 0         # replays of fused talker-step graphs == frames
        self.win = trace_window
        self.use_profiler = use_profiler
        self.prof = None
        self._in_win = False

    def on_prefill_end(self):
        if self.prefill_end is None:
            self.prefill_end = time.perf_counter()

    def on_frame(self, idx: int):
        now = time.perf_counter()
        if self.frames:
            self.frames[-1] = (self.frames[-1][0], now)
        self.frames.append((now, now))
        if not self.use_profiler:
            return
        w = self.win
        if w and w[0] <= idx < w[1]:
            if not self._in_win:
                self.prof.start()
                self._in_win = True
            with torch.profiler.record_function(f"qtt_frame_{idx}"):
                torch.zeros(1)
        elif self._in_win and idx >= (w[1] if w else 0):
            self.prof.stop()
            self._in_win = False

    def on_frame_end(self):
        now = time.perf_counter()
        if self.frames:
            self.frames[-1] = (self.frames[-1][0], now)

    def on_replay(self, kind: str):
        """One graph replay. A fused talker-step replay IS one decode frame."""
        self.replays.append(time.perf_counter())
        if kind == "fused_talker":
            self.on_frame(self.fused_frames)
            self.fused_frames += 1
            self.on_frame_end()

    def close(self):
        now = time.perf_counter()
        if self.frames:
            self.frames[-1] = (self.frames[-1][0], now)
        if self.use_profiler and self._in_win:
            self.prof.stop()
            self._in_win = False
        self.gen_end = now


# --------------------------------------------------------------------------- #
def wire_hooks(tts, obs: FrameObserver, backend: str):
    """Signature-preserving observers; returns undo()."""
    CURRENT["obs"] = obs
    undo = []

    # 1) talker.model.forward: prefill + per-frame decode step (official/pred_graph)
    tm = tts.model.talker.model.forward
    state = {"n": 0}

    @functools.wraps(tm)
    def tm2(*a, **k):
        state["n"] += 1
        n = state["n"]
        if n >= 2 and backend in ("official", "pred_graph"):
            obs.on_frame(n - 2)
            t0 = time.perf_counter()
            out = tm(*a, **k)
            obs.talker_ms.append((time.perf_counter() - t0) * 1e3)
            obs.on_frame_end()
        else:
            out = tm(*a, **k)
            obs.on_prefill_end()
        return out

    tts.model.talker.model.forward = tm2
    undo.append(lambda: setattr(tts.model.talker.model, "forward", tm))

    # 2) official nested predictor generate wall
    if backend == "official":
        pred = tts.model.talker.code_predictor
        pg = pred.generate

        @functools.wraps(pg)
        def pg2(*a, **k):
            t0 = time.perf_counter()
            r = pg(*a, **k)
            obs.predictor_ms.append((time.perf_counter() - t0) * 1e3)
            return r

        pred.generate = pg2
        undo.append(lambda: setattr(pred, "generate", pg))

    from qtt.core import PredictorRunner, TalkerStepRunner

    # 3) F1 frames
    if backend == "static_eager":
        orig = TalkerStepRunner.step_eager
        fidx = {"i": 0}

        @functools.wraps(orig)
        def se2(self, *a, **k):
            i = fidx["i"]
            fidx["i"] += 1
            obs.on_frame(i)
            t0 = time.perf_counter()
            r = orig(self, *a, **k)
            obs.talker_ms.append((time.perf_counter() - t0) * 1e3)
            obs.on_frame_end()
            return r

        TalkerStepRunner.step_eager = se2
        undo.append(lambda: setattr(TalkerStepRunner, "step_eager", orig))
        undo.append(lambda: fidx.__setitem__("i", 0))

    # 4) replay proxies (dispatch through CURRENT so warmup-built runners report
    #    to whichever observer is active, not to their creation-time observer)
    class GProxy:
        def __init__(self, g, kind):
            self._g = g
            self._kind = kind

        def replay(self):
            if CURRENT["annotate"]:
                with torch.profiler.record_function("qtt_graph_replay"):
                    r = self._g.replay()
            else:
                r = self._g.replay()
            if CURRENT["obs"] is not None:
                CURRENT["obs"].on_replay(self._kind)
            return r

    def wrap_talker_graph(self):
        if self.graph is not None and not isinstance(self.graph, GProxy):
            self.graph = GProxy(self.graph, "fused_talker")

    def wrap_pred_graphs(self):
        for tag, g in list(getattr(self, "_graphs", {}).items()):
            if g is not None and not isinstance(g, GProxy):
                self._graphs[tag] = GProxy(g, "predictor")

    ob = TalkerStepRunner.build

    @functools.wraps(ob)
    def build2(self, *a, **k):
        r = ob(self, *a, **k)
        wrap_talker_graph(self)
        return r

    TalkerStepRunner.build = build2
    undo.append(lambda: setattr(TalkerStepRunner, "build", ob))

    pb = PredictorRunner.build

    @functools.wraps(pb)
    def pbuild2(self, *a, **k):
        r = pb(self, *a, **k)
        wrap_pred_graphs(self)
        return r

    PredictorRunner.build = pbuild2
    undo.append(lambda: setattr(PredictorRunner, "build", pb))

    def undo_all():
        CURRENT["obs"] = None
        for f in reversed(undo):
            f()

    return undo_all


# --------------------------------------------------------------------------- #
def run(cmd: str, pub_dir: str, repo_dir: str) -> int:
    global PUB, REPO
    PUB, REPO = pub_dir, repo_dir

    import sys
    sys.path.insert(0, os.path.join(REPO, "research", "QTT-GRAPH-1.0"))
    sys.path.insert(0, os.path.join(REPO, "research", "QTT-GRAPH-1.0", "scripts"))
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import bench_b0 as b0  # noqa: E402
    from qwen3_tts_rocm import loader  # noqa: E402
    from qtt import GraphRuntime, ensure_runnable_attention  # noqa: E402

    RAW = os.path.join(PUB, "profiling", "raw")
    os.makedirs(RAW, exist_ok=True)
    platform = ensure_runnable_attention()
    t0 = time.perf_counter()
    tts = loader.load("voice-design")
    load_s = time.perf_counter() - t0

    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])[0]
    instruct = b0.ASSETS["voice_description_v4_0"]
    SEED = 101
    WIN = (30, 40)

    rts = {b: GraphRuntime(tts, b) for b in ("static_eager", "pred_graph", "full_graph")}

    ref = {}
    with open(os.path.join(REPO, "research", "QTT-GRAPH-1.0", "benchmark",
                           "h2h_voice-design_sdpa_math_q0.json"), encoding="utf-8") as f:
        for r in json.load(f)["records"]:
            if r["scenario"] == "vd_short" and r["seed"] == SEED and r["backend"] in ("official", "full_graph"):
                ref[r["backend"]] = {"codes_sha256": r["codes_sha256"], "pcm_sha256": r["pcm_sha256"],
                                     "frames": r["frames"]}
    print("formal reference hashes:", json.dumps(ref), flush=True)

    dec = tts.model.speech_tokenizer.decode

    def generate(backend: str, obs: FrameObserver, rt=None, max_new_tokens=None):
        undo = wire_hooks(tts, obs, backend)
        box = {}

        @functools.wraps(dec)
        def dec2(*a, **k):
            r = dec(*a, **k)
            items = a[0] if a else k.get("x")
            if items:
                box["codes"] = items[0]["audio_codes"].detach().clone()
            return r

        tts.model.speech_tokenizer.decode = dec2
        if rt is not None:
            rt.install()
        kw = {} if max_new_tokens is None else {"max_new_tokens": max_new_tokens}
        try:
            torch.cuda.synchronize()
            obs.gen_start = time.perf_counter()
            torch.manual_seed(SEED)
            wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto", **kw)
            torch.cuda.synchronize()
            obs.close()
        finally:
            if rt is not None:
                rt.remove()
            tts.model.speech_tokenizer.decode = dec
            undo()
        wav = np.asarray(wavs[0], dtype=np.float32)
        codes = box["codes"]
        rec = {"backend": backend, "seed": SEED,
               "wall_s": round(obs.gen_end - obs.gen_start, 3),
               "frames": int(codes.shape[0]), "sr": int(sr),
               "codes_shape": list(codes.shape), "audio_s": round(len(wav) / sr, 3),
               "codes_sha256": sha_bytes(codes.contiguous().cpu().numpy().tobytes()),
               "pcm_sha256": sha_bytes(wav.tobytes())}
        return rec, wav, sr, codes

    out = {"schema": "qtt-pub/profiling", "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "platform": platform, "torch": torch.__version__, "hip": torch.version.hip,
           "gpu": torch.cuda.get_device_name(0), "load_s": round(load_s, 2),
           "workload": {"scenario": "vd_short", "seed": SEED, "text_key": "casting_short_vd",
                        "model": "voice-design", "natural_eos": True,
                        "trace_window_frames": list(WIN)},
           "formal_reference": ref, "phases": [], "traces": [], "capture": {}}

    # ---------- warmups (captures land here; never a measurement) ----------
    for b in ("static_eager", "pred_graph", "full_graph"):
        rt = rts[b]
        obs = FrameObserver()
        undo = wire_hooks(tts, obs, b)
        rt.install()
        try:
            torch.manual_seed(777)
            tts.generate_voice_design(text=text, instruct=instruct, language="auto", max_new_tokens=48)
            torch.cuda.synchronize()
        finally:
            rt.remove()
            undo()
        print(f"[warmup] {b} capture_ms={rt.stats['capture_ms']}", flush=True)

    # ---------- A. phase runs (no profiler) ----------
    for b in ("official", "static_eager", "pred_graph", "full_graph"):
        obs = FrameObserver()
        rec, wav, sr, codes = generate(b, obs, rt=rts.get(b))
        fr = [(e - s) * 1e3 for s, e in obs.frames]
        rt = rts.get(b)
        entry = {"backend": b, "wall_s": rec["wall_s"], "frames": rec["frames"],
                 "audio_s": rec["audio_s"], "codes_sha256": rec["codes_sha256"],
                 "pcm_sha256": rec["pcm_sha256"],
                 "bitexact_vs_formal": {k: (ref["official"].get(k) == rec[k])
                                        for k in ("codes_sha256", "pcm_sha256")},
                 "phase_ms": {"prefill": round((obs.prefill_end - obs.gen_start) * 1e3, 2),
                              "decode_loop": round(((obs.frames[-1][1] if obs.frames else obs.prefill_end)
                                                    - (obs.prefill_end or obs.gen_start)) * 1e3, 2)},
                 "first_frame_ms": round(fr[0], 2) if fr else None,
                 "stable_frame_ms_median": round(float(np.median(fr[5:])), 2) if len(fr) > 6 else None,
                 "frame_ms": [round(x, 2) for x in fr],
                 "predictor_ms_per_frame": [None if np.isnan(x) else round(x, 2)
                                            for x in obs.predictor_ms] if obs.predictor_ms else None,
                 "talker_ms_per_frame": [round(x, 2) for x in obs.talker_ms] if obs.talker_ms else None,
                 "replays_observed": len(obs.replays),
                 "capture_ms": dict(rt.stats["capture_ms"]) if rt else None,
                 "grows": rt.stats["grows"] if rt else 0,
                 "fallbacks": rt.stats["fallbacks"] if rt else []}
        out["phases"].append(entry)
        print("[phases]", json.dumps({k: entry[k] for k in
                                      ("backend", "wall_s", "frames", "bitexact_vs_formal",
                                       "phase_ms", "stable_frame_ms_median", "replays_observed")}), flush=True)
        del wav, codes

    # ---------- B. trace runs (profiler on the stable window WIN) ----------
    from torch.profiler import ProfilerActivity, profile
    for b in ("official", "static_eager", "pred_graph", "full_graph"):
        obs = FrameObserver(trace_window=WIN, use_profiler=True)
        obs.prof = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        CURRENT["annotate"] = True
        rec, wav, sr, codes = generate(b, obs, rt=rts.get(b))
        CURRENT["annotate"] = False
        tr_gz = os.path.join(RAW, f"{b}_trace.json.gz")
        obs.prof.export_chrome_trace(tr_gz[:-3])
        with open(tr_gz[:-3], "rb") as fi, gzip.open(tr_gz, "wb") as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)
        os.remove(tr_gz[:-3])
        ka = obs.prof.key_averages()
        rows = [{"op": r.key[:120], "count": r.count,
                 "cpu_total_us": round(getattr(r, "cpu_time_total", 0) or 0, 1),
                 "self_device_us": round(getattr(r, "self_device_time_total", 0) or 0, 1)}
                for r in sorted(ka, key=lambda r: -(getattr(r, "self_device_time_total", 0) or 0))[:60]]
        entry = {"backend": b, "trace_gz": os.path.relpath(tr_gz, PUB).replace("\\", "/"),
                 "trace_bytes_gz": os.path.getsize(tr_gz), "window_frames": list(WIN),
                 "bitexact_vs_formal": {k: (ref["official"].get(k) == rec[k])
                                        for k in ("codes_sha256", "pcm_sha256")},
                 "bitexact_note": "all graph backends are compared against the official q0 seed-101 "
                                  "record (the F1/F2 bit-exactness control of the sealed ablation)",
                 "wall_s_profiled": rec["wall_s"], "frames": rec["frames"],
                 "replays_observed": len(obs.replays),
                 "top_ops_by_self_device": rows}
        out["traces"].append(entry)
        print(f"[trace] {b}: {os.path.getsize(tr_gz)/1e6:.1f} MB gz codes_exact="
              f"{ref.get(b, {}).get('codes_sha256') == rec['codes_sha256']}", flush=True)
        del wav, codes

    # ---------- C. capture trace: fresh cap-1024 runner, profiler over whole run ----------
    CURRENT["annotate"] = True
    rt_cap = GraphRuntime(tts, "full_graph", hint_frames=600)
    obs = FrameObserver()
    undo = wire_hooks(tts, obs, "full_graph")
    rt_cap.install()
    try:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            torch.cuda.synchronize()
            obs.gen_start = time.perf_counter()
            torch.manual_seed(SEED)
            wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto")
            torch.cuda.synchronize()
            obs.close()
    finally:
        rt_cap.remove()
        undo()
        CURRENT["annotate"] = False
    tr_gz = os.path.join(RAW, "full_graph_capture_trace.json.gz")
    prof.export_chrome_trace(tr_gz[:-3])
    with open(tr_gz[:-3], "rb") as fi, gzip.open(tr_gz, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    os.remove(tr_gz[:-3])
    out["capture"] = {"trace_gz": os.path.relpath(tr_gz, PUB).replace("\\", "/"),
                      "trace_bytes_gz": os.path.getsize(tr_gz),
                      "capture_ms_stats": dict(rt_cap.stats["capture_ms"]),
                      "replays": rt_cap.stats["replays"], "grows": rt_cap.stats["grows"],
                      "replays_observed": len(obs.replays),
                      "wall_s": round(obs.gen_end - obs.gen_start, 3),
                      "frame_ms": [round((e - s) * 1e3, 2) for s, e in obs.frames],
                      "bucket": "cap1024 (hint_frames=600)", "note": "replay #1 follows capture "
                      "in the same trace; frames carry qtt_graph_replay annotations"}
    print(f"[capture] {os.path.getsize(tr_gz)/1e6:.1f} MB gz capture_ms="
          f"{rt_cap.stats['capture_ms']}", flush=True)

    jdump(out, os.path.join(PUB, "profiling", "profile_frame_breakdown.json"))
    return 0
