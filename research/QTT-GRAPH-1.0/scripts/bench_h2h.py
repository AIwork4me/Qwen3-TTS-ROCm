#!/usr/bin/env python
"""bench_h2h.py — QTT-GRAPH-1.0 / R8 formal head-to-head with real audio.

One process = one loaded model = one attention flavour. Inside the process the
backends are INTERLEAVED (rep -> scenario -> backend) so clock / thermal drift
hits every backend alike; run the same command with --tag p0 / --tag p1 to get
independent processes. Formal timing is the untouched `generate_voice_design` /
`generate_voice_clone` call wall time; the only observer is a call-through
wrapper on `speech_tokenizer.decode` (once per generation) that keeps a copy of
the codec codes. No per-layer sync, no timers inside the model.

Backends
  official      untouched official path (B1 when --attn sdpa_math, B2 when --attn eager)
  lean_eager    control: official forwards, lean `_sample` loop (no graph)
  pred_graph    H1 / F2  predictor loop captured, official HF talker loop
  talker_graph  H2 / F3  talker step captured, official eager predictor generate
  full_graph    H3 / F4  predictor + talker step captured in ONE graph
  hybrid        H4 / F5  per request: full_graph or pred_graph (decision recorded)

Reference for Base ICL: if the ENGINEERING_TEST_ONLY reference does not exist it is
generated here with the official path (seed 101, F01 V4.0 description) and marked
ENGINEERING_TEST_ONLY. It is NOT an approved F01 asset.

Usage (from the repository root):
  .venv/Scripts/python.exe research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design \
      --backends official,lean_eager,pred_graph,talker_graph,full_graph,hybrid \
      --scenarios vd_short,vd_tech --reps 3 --tag p0
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
import bench_b0 as b0  # noqa: E402  (F01 dictionary conversion, reference paths)
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

WAV_ROOT = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.0", "h2h")
EOS = 2150
# scenario -> (model alias, F01 text key, seed, kind)
SCEN = {"vd_short": ("voice-design", "casting_short_vd", 101, "vd"),
        "vd_tech": ("voice-design", "new_text_a", 102, "vd"),
        "vd_mid": ("voice-design", "new_text_b", 103, "vd"),
        "vd_long": ("voice-design", "new_text_c_full_regression", 104, "vd"),
        "base_short": ("base", "new_text_a", 201, "base"),
        "base_tech": ("base", "new_text_b", 202, "base"),
        "base_long": ("base", "new_text_c_full_regression", 203, "base")}
GRAPH_BACKENDS = ("lean_eager", "pred_graph", "talker_graph", "full_graph", "hybrid")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _rt_delta(rt, before: dict) -> dict:
    d = {"replays": rt.stats["replays"] - before["replays"],
         "graph_frames": rt.stats["graph_frames"] - before["graph_frames"],
         "eager_frames": rt.stats.get("eager_frames", 0) - before.get("eager_frames", 0),
         "lean_frames": rt.stats["lean_frames"] - before["lean_frames"],
         "grows": rt.stats["grows"] - before["grows"],
         "fallbacks": rt.stats["fallbacks"][len(before["fallbacks"]):],
         "captured_this_run_ms": {k: v for k, v in rt.stats["capture_ms"].items()
                                  if k not in before["capture_ms"]},
         "hybrid_decisions": rt.stats.get("hybrid_decisions", [])[len(before.get("hybrid_decisions", [])):]}
    return d


def run_one(tts, kind, text, seed, backend, rt=None, instruct=None, prompt_items=None, max_new_tokens=None,
            gen_kw=None):
    """One timed generation. Returns the record and the (wav, sr, codes)."""
    box: dict = {}
    dec = tts.model.speech_tokenizer.decode

    @functools.wraps(dec)
    def dec2(*a, **k):
        r = dec(*a, **k)
        items = a[0] if a else k.get("x")
        if items:
            box["codes"] = items[0]["audio_codes"].detach().clone()
        return r

    tts.model.speech_tokenizer.decode = dec2
    kw = {**(gen_kw or {})}
    if max_new_tokens is not None:
        kw["max_new_tokens"] = max_new_tokens
    before = json.loads(json.dumps(rt.stats, default=str)) if rt is not None else None
    if rt is not None:
        rt.install()
    try:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        if kind == "vd":
            wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto", **kw)
        else:
            wavs, sr = tts.generate_voice_clone(text=text, language="auto", voice_clone_prompt=prompt_items, **kw)
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
        peak = {"allocated_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
                "reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1)}
    finally:
        if rt is not None:
            rt.remove()
        tts.model.speech_tokenizer.decode = dec
    wav = np.asarray(wavs[0], dtype=np.float32)
    codes = box["codes"]
    frames = int(codes.shape[0])
    audio_s = len(wav) / sr
    cap = int(max_new_tokens) if max_new_tokens else 2048      # official default max_new_tokens
    rec = {"backend": backend, "seed": seed, "wall_s": round(wall, 3), "audio_s": round(audio_s, 3),
           "frames": frames, "sr": int(sr), "codes_shape": list(codes.shape),
           "samples_per_frame": round(len(wav) / frames, 2) if frames else None,
           "rtf": round(wall / audio_s, 4) if audio_s else None,
           "realtime_speed": round(audio_s / wall, 4),
           "ms_per_frame": round(wall * 1e3 / frames, 2) if frames else None,
           "frames_per_s": round(frames / wall, 2),
           "codes_sha256": sha256_bytes(codes.contiguous().cpu().numpy().tobytes()),
           "pcm_sha256": sha256_bytes(wav.tobytes()),
           "pcm_peak": round(float(np.abs(wav).max()), 4) if len(wav) else None,
           "eos_in_codes": int((codes[:, 0] == EOS).sum()), "last_cb0": int(codes[-1, 0]) if frames else None,
           "peak_vram": peak,
           "max_new_tokens_effective": cap,
           "complete": bool(frames and frames < cap - 1),      # frames == cap-1 => hit the limit, not natural EOS
           "runtime": _rt_delta(rt, before) if rt is not None else None}
    return rec, wav, sr, codes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["voice-design", "base"], default="voice-design")
    ap.add_argument("--attn", choices=["sdpa_math", "eager"], default="sdpa_math",
                    help="attention of the LOADED model: sdpa_math = official sdpa impl + MATH backend (B1); "
                         "eager = transformers eager attention (B2). Graph backends are only qualified for sdpa_math.")
    ap.add_argument("--backends", default="official,full_graph")
    ap.add_argument("--scenarios", default="vd_short,vd_tech")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--warmup-frames", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=None, help="smoke tests only (default: official 2048)")
    ap.add_argument("--tag", default="p0", help="process tag (p0, p1, ...) for multi-process runs")
    ap.add_argument("--hint-frames", type=int, default=None,
                    help="pass an expected frame count to the graph runtime (pre-selects one bucket)")
    ap.add_argument("--no-reference", action="store_true", help="never generate the ICL reference in this process")
    a = ap.parse_args()
    backends = [x.strip() for x in a.backends.split(",") if x.strip()]
    scenarios = [x.strip() for x in a.scenarios.split(",") if x.strip()]
    bad = [s for s in scenarios if s not in SCEN] + [b for b in backends
                                                     if b != "official" and b not in GRAPH_BACKENDS]
    if bad:
        ap.error(f"unknown backend/scenario {bad}")
    if a.attn == "eager" and any(b in GRAPH_BACKENDS and b != "lean_eager" for b in backends):
        ap.error("graph backends are qualified for --attn sdpa_math only")
    want = {SCEN[s][0] for s in scenarios}
    if want != {a.model}:
        ap.error(f"scenarios {scenarios} belong to model {want}, not {a.model}")

    platform = ensure_runnable_attention()
    start = time.perf_counter()
    t0 = time.perf_counter()
    load_kw = {"attn_implementation": "eager"} if a.attn == "eager" else {}
    tts = loader.load(a.model, **load_kw)
    load_s = time.perf_counter() - t0
    out = {"schema": "qtt-graph-1.0/h2h", "tag": a.tag, "model": a.model, "attn": a.attn, "platform": platform,
           "torch": torch.__version__, "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
           "run_ts": time.strftime("%Y-%m-%dT%H:%M:%M"), "reps": a.reps, "backends": backends,
           "scenarios": scenarios, "max_new_tokens": a.max_new_tokens, "hint_frames": a.hint_frames,
           "load_s": round(load_s, 2), "instrumentation": "observer on speech_tokenizer.decode only (1 call/generation)",
           "conventions": {"rtf": "generation_s / audio_s", "realtime_speed": "audio_s / generation_s",
                           "frame_rate_hz": 12.5},
           "warmup": [], "records": []}
    out_path = os.path.join(MISSION, "benchmark", f"h2h_{a.model}_{a.attn}_{a.tag}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    wav_dir = os.path.join(WAV_ROOT, a.model, a.attn, a.tag)
    os.makedirs(wav_dir, exist_ok=True)
    rts = {b: GraphRuntime(tts, b, hint_frames=a.hint_frames) for b in backends if b in GRAPH_BACKENDS}

    def save():
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1, ensure_ascii=False)

    def gen(backend, scen, seed, **kw):
        kind = SCEN[scen][3]
        return run_one(tts, kind, TEXTS[scen][0], seed, backend, rt=rts.get(backend),
                       instruct=b0.ASSETS["voice_description_v4_0"] if kind == "vd" else None,
                       prompt_items=PROMPT if kind == "base" else None, **kw)

    TEXTS = {s: b0.spoken_text(b0.ASSETS["texts"][SCEN[s][1]]["display_text"]) for s in SCEN}
    # ---- reference voice for Base ICL (ENGINEERING_TEST_ONLY, never auto-approved) ----
    PROMPT = None
    if a.model == "voice-design" and not a.no_reference and not os.path.exists(b0.REF_WAV):
        rec, wav, sr, _ = run_one(tts, "vd", TEXTS["vd_short"][0], 101, "official",
                                  instruct=b0.ASSETS["voice_description_v4_0"])
        os.makedirs(b0.REF_DIR, exist_ok=True)
        sf.write(b0.REF_WAV, wav, sr)
        open(b0.REF_TEXT_FILE, "w", encoding="utf-8").write(TEXTS["vd_short"][0])
        json.dump({"marker": "ENGINEERING_TEST_ONLY",
                   "note": "generated by the official path (VoiceDesign, F01 V4.0 description, seed 101) as a "
                           "traceable engineering reference for Base ICL. NOT a user-approved F01 asset.",
                   "seed": 101, "sr": sr, "sha256": b0.sha256_file(b0.REF_WAV), "attn": a.attn,
                   "dict_hits": TEXTS["vd_short"][1], "record": rec},
                  open(b0.REF_MANIFEST, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
        rec["role"] = "reference_generation_not_a_benchmark_sample"
        out["reference_generation"] = rec
        print("[h2h] reference generated (ENGINEERING_TEST_ONLY):", json.dumps(rec)[:300], flush=True)
    if a.model == "base":
        if not (os.path.exists(b0.REF_WAV) and os.path.exists(b0.REF_TEXT_FILE)):
            raise SystemExit("ICL reference missing; run the voice-design official process first")
        t0 = time.perf_counter()
        PROMPT = tts.create_voice_clone_prompt(ref_audio=b0.REF_WAV, ref_text=open(b0.REF_TEXT_FILE, encoding="utf-8").read())
        out["icl_ref_encode_s"] = round(time.perf_counter() - t0, 3)
        out["icl_ref"] = {"marker": "ENGINEERING_TEST_ONLY", "sha256": b0.sha256_file(b0.REF_WAV)}
        out["icl_prompt_policy"] = "prompt encoded once per process and reused by every backend (B3 prompt reuse)"

    # ---- warm-up: every backend once, short output, not a sample ----
    for b in backends:
        rec, *_ = gen(b, scenarios[0], 777, max_new_tokens=a.warmup_frames)
        rec.update({"scenario": scenarios[0], "role": "warmup"})
        out["warmup"].append(rec)
        print(f"[h2h] warmup {b}: {json.dumps({k: rec[k] for k in ('wall_s', 'frames', 'peak_vram')})} "
              f"captured={rec['runtime'] and rec['runtime']['captured_this_run_ms']}", flush=True)
    save()

    # ---- formal interleaved samples ----
    for rep in range(a.reps):
        for scen in scenarios:
            for b in backends:
                seed = SCEN[scen][2] + rep
                rec, wav, sr, _ = gen(b, scen, seed, **({"max_new_tokens": a.max_new_tokens} if a.max_new_tokens else {}))
                rel = os.path.join(wav_dir, f"{scen}_{b}_rep{rep}_seed{seed}.wav")
                sf.write(rel, wav, sr)
                rec.update({"scenario": scen, "rep": rep, "text_key": SCEN[scen][1], "text_chars": len(TEXTS[scen][0]),
                            "wav": os.path.relpath(rel, REPO).replace("\\", "/"), "wav_sha256": b0.sha256_file(rel)})
                out["records"].append(rec)
                save()
                print(f"[h2h] {scen} {b} rep{rep}: wall={rec['wall_s']}s audio={rec['audio_s']}s frames={rec['frames']} "
                      f"speed={rec['realtime_speed']}x ms/frame={rec['ms_per_frame']} grows={rec['runtime'] and rec['runtime']['grows']} "
                      f"captured={rec['runtime'] and rec['runtime']['captured_this_run_ms']} "
                      f"fallback={rec['runtime'] and rec['runtime']['fallbacks']}", flush=True)
    out["done"] = True
    out["process_elapsed_min"] = round((time.perf_counter() - start) / 60, 1)
    save()
    print(f"[h2h] written {out_path} ({len(out['records'])} records)", flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    hard_exit(code)         # this platform can hang in interpreter teardown after HIP-graph work
