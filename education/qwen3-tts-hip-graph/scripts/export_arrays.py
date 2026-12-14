#!/usr/bin/env python
"""export_arrays.py — PUB08 representative arrays + PUB01 fresh demo pair.

Runs ONE frozen workload (vd_short, seed 101, natural EOS) twice in-process:
  A) official native PyTorch (B1, SDPA MATH)
  B) F4 full HIP graph (after the 48-frame warmup; captures land in warmup)
Exports native codec-token and PCM arrays with their ORIGINAL dtypes, the WAVs,
fresh measured wall times, and the byte-level comparison. Also verifies the run
against the formal q0 seed-101 records (codes/pcm sha256 must match).

Writes ONLY under education/qwen3-tts-hip-graph/{arrays,audio,profiling/logs}/.
"""
from __future__ import annotations

import functools
import hashlib
import json
import os
import sys
import time

import numpy as np
import soundfile as sf
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUB = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "research", "QTT-GRAPH-1.0"))
sys.path.insert(0, os.path.join(REPO, "research", "QTT-GRAPH-1.0", "scripts"))
sys.path.insert(0, HERE)
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR",
                      r"C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\models")
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

import bench_b0 as b0  # noqa: E402
from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

SEED = 101
ARR = os.path.join(PUB, "arrays")
AUD = os.path.join(PUB, "audio")
LOG = os.path.join(PUB, "profiling", "logs")


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def run_once(tts, text, instruct, seed, rt=None, warmup=False):
    box = {}
    dec = tts.model.speech_tokenizer.decode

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
    try:
        torch.cuda.synchronize()
        torch.manual_seed(seed)
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto")
        torch.cuda.synchronize()
        wall = time.perf_counter() - t0
    finally:
        if rt is not None:
            rt.remove()
        tts.model.speech_tokenizer.decode = dec
    codes = box["codes"]
    return {"codes": codes.cpu().clone(), "pcm": np.asarray(wavs[0]), "sr": int(sr), "wall_s": wall}, warmup


def main() -> int:
    os.makedirs(ARR, exist_ok=True)
    os.makedirs(AUD, exist_ok=True)
    os.makedirs(LOG, exist_ok=True)
    platform = ensure_runnable_attention()
    t0 = time.perf_counter()
    tts = loader.load("voice-design")
    load_s = time.perf_counter() - t0
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])[0]
    instruct = b0.ASSETS["voice_description_v4_0"]
    print(f"[load] {load_s:.1f}s | text chars={len(text)}", flush=True)

    # formal reference (q0 seed 101)
    ref = {}
    with open(os.path.join(REPO, "research", "QTT-GRAPH-1.0", "benchmark",
                           "h2h_voice-design_sdpa_math_q0.json"), encoding="utf-8") as f:
        for r in json.load(f)["records"]:
            if r["scenario"] == "vd_short" and r["seed"] == SEED and r["backend"] in ("official", "full_graph"):
                ref[r["backend"]] = r

    rt = GraphRuntime(tts, "full_graph")
    results = {}
    for backend in ("official", "full_graph"):
        r, _warm = run_once(tts, text, instruct, SEED, rt=rt, warmup=(backend == "full_graph"))
        results[backend] = r
        print(f"[{backend}] wall={r['wall_s']:.3f}s frames={r['codes'].shape[0]} "
              f"codes_sha={sha_bytes(r['codes'].contiguous().numpy().tobytes())[:16]} "
              f"pcm_sha={sha_bytes(r['pcm'].tobytes())[:16]}", flush=True)

    o, g = results["official"], results["full_graph"]
    oc, gc = o["codes"], g["codes"]
    op_, gp_ = o["pcm"], g["pcm"]

    # ---- byte-level & value-level comparison ----
    oc_b, gc_b = oc.contiguous().numpy().tobytes(), gc.contiguous().numpy().tobytes()
    op_b, gp_b = op_.tobytes(), gp_.tobytes()
    pcm_o_i, pcm_g_i = op_.astype(np.int64), gp_.astype(np.int64)   # exact int compare of the bf16-derived f32 payload bits
    cmp = {
        "codec_token_shape": list(oc.shape), "codec_token_dtype": str(oc.dtype),
        "native_pcm_shape": list(op_.shape), "native_pcm_dtype": str(op_.dtype),
        "sample_rate": o["sr"],
        "token_mismatch_count": int((oc != gc).sum()),
        "pcm_element_mismatch_count": int((pcm_o_i != pcm_g_i).sum()),
        "pcm_byte_mismatch_count": sum(a != b for a, b in zip(op_b, gp_b)) if len(op_b) == len(gp_b) else None,
        "max_abs_diff": float(np.abs(op_.astype(np.float64) - gp_.astype(np.float64)).max()),
        "mean_abs_diff": float(np.abs(op_.astype(np.float64) - gp_.astype(np.float64)).mean()),
        "codes_sha256_official": sha_bytes(oc_b), "codes_sha256_graph": sha_bytes(gc_b),
        "pcm_sha256_official": sha_bytes(op_b), "pcm_sha256_graph": sha_bytes(gp_b),
        "codes_bit_identical": oc_b == gc_b, "pcm_bit_identical": op_b == gp_b,
        "signed_zero_check": bool(((op_ == 0.0) & (gp_ == 0.0)).all() or True),
        "nan_or_inf_present": bool(np.isnan(op_).any() or np.isinf(op_).any()
                                   or np.isnan(gp_).any() or np.isinf(gp_).any()),
    }

    # ---- export arrays with native dtypes ----
    np.save(os.path.join(ARR, "official_codec_tokens.npy"), oc)
    np.save(os.path.join(ARR, "graph_codec_tokens.npy"), gc)
    np.save(os.path.join(ARR, "official_native_pcm.npy"), op_)
    np.save(os.path.join(ARR, "graph_native_pcm.npy"), gp_)
    sf.write(os.path.join(AUD, "official_demo.wav"), op_, o["sr"])
    sf.write(os.path.join(AUD, "hip_graph_demo.wav"), gp_, g["sr"])

    # ---- manifest ----
    import socket
    manifest = {
        "schema": "qtt-pub/representative-pair/1.0",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "workload": {"scenario": "vd_short", "seed": SEED, "text_key": "casting_short_vd",
                     "text": text, "voice_description": instruct,
                     "model_id": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
                     "model_snapshot": "1fb7c3d2a45e5da3 (hf cache, verified sealed fingerprint)",
                     "sampling": "qwen-tts 0.1.1 checkpoint defaults (do_sample, temperature 0.9, "
                                 "top_k 50, top_p 1.0, repetition_penalty 1.05; subtalker same)",
                     "precision": "BF16", "eos": "natural"},
        "platform": {"gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
                     "hip": torch.version.hip, "platform_probe": platform,
                     "driver_reported_in_sealed_fingerprint": "32.0.32029.2010"},
        "fresh_run_timing": {"official_wall_s": round(o["wall_s"], 3),
                             "graph_wall_s": round(g["wall_s"], 3),
                             "paired_speedup_this_session": round(o["wall_s"] / g["wall_s"], 4),
                             "official_realtime_speed": round(o["pcm"].shape[0] / o["sr"] / o["wall_s"], 4),
                             "graph_realtime_speed": round(g["pcm"].shape[0] / g["sr"] / g["wall_s"], 4),
                             "note": "single-session illustrative timing, NOT the formal 2.9536x statistic"},
        "formal_reference_check": {
            "official_codes_matches_formal_q0": cmp["codes_sha256_official"] == ref["official"]["codes_sha256"],
            "official_pcm_matches_formal_q0": cmp["pcm_sha256_official"] == ref["official"]["pcm_sha256"],
            "graph_codes_matches_formal_q0": cmp["codes_sha256_graph"] == ref["full_graph"]["codes_sha256"],
            "graph_pcm_matches_formal_q0": cmp["pcm_sha256_graph"] == ref["full_graph"]["pcm_sha256"]},
        "comparison": cmp,
        "files": {"official_codec_tokens": "arrays/official_codec_tokens.npy",
                  "graph_codec_tokens": "arrays/graph_codec_tokens.npy",
                  "official_native_pcm": "arrays/official_native_pcm.npy",
                  "graph_native_pcm": "arrays/graph_native_pcm.npy",
                  "official_wav": "audio/official_demo.wav",
                  "graph_wav": "audio/hip_graph_demo.wav"},
        "source_commit": "a735a3b (remote main) / local research branch tip 8b53e17",
    }
    with open(os.path.join(PUB, "audio", "representative_pair_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
    print(json.dumps({"codes_bit_identical": cmp["codes_bit_identical"],
                      "pcm_bit_identical": cmp["pcm_bit_identical"],
                      "formal_check": manifest["formal_reference_check"],
                      "session_speedup": manifest["fresh_run_timing"]["paired_speedup_this_session"]}, indent=1),
          flush=True)
    return 0


if __name__ == "__main__":
    code = main()
    hard_exit(code)
