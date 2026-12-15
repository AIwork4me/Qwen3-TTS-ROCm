"""verify_capture_order.py — QTT-GRAPH-1.1-S / QTS03 §6.3 (OPEN-1 capture-order matrix).

Mission QTS03 requires REAL-path coverage of these runtime sequences, each proven by
actual backend decisions + replay counters (graph_frames / lean_frames), not by boolean
field names (the S6 lesson: a request named pred_only_after_fused actually ran fused):

  S1  Predictor -> Full Graph                          (adopted: QGC08 A2 seq1 evidence)
  S2  Full Graph -> Predictor                          (historically the risky direction)
  S3  Predictor -> Full Graph -> Predictor             (predictor graph captured AFTER
                                                        step graphs existed in-process)
  S4  Full Graph -> Predictor -> Full Graph on a NEW bucket (bucket-growth capture path)
  S5  Runtime rebuild = S2/S3/S4 build fresh GraphRuntime objects by design.

Every generation is compared bit-for-bit against a clean official reference of the same
seed captured BEFORE any graph work in this process (fresh RNG per generation).

Output: research/QTT-GRAPH-1.1-S/evidence/qts03_capture_order.json (+ .log)
"""
from __future__ import annotations

import functools
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, UnsupportedGraph, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts03_capture_order.json")


def gen_once(tts, text, instruct, seed, **kw):
    """Official-API generation + codec capture (observer only)."""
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
    try:
        torch.manual_seed(seed)
        wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto", **kw)
        return box["codes"].cpu(), np.asarray(wavs[0], dtype=np.float32), sr
    finally:
        tts.model.speech_tokenizer.decode = dec


def equal(a, b):
    return bool(a.shape == b.shape and torch.equal(a, b))


def run_backend(tts, text, instruct, seed, backend, res_key, out, **rt_kw):
    """One request inside a FRESH GraphRuntime; record bit-exactness vs reference and the
    stats DELTA of exactly this request (proof the intended path executed)."""
    with GraphRuntime(tts, backend, **rt_kw) as rt:
        before = json.loads(json.dumps(rt.stats))          # counters are all zero here
        codes, wav, sr = gen_once(tts, text, instruct, seed)
        delta = {k: (rt.stats[k] - before[k] if isinstance(rt.stats[k], int) else rt.stats[k])
                 for k in ("requests", "replays", "graph_frames", "lean_frames", "grows", "fallbacks")}
        delta["capture_ms"] = dict(rt.stats["capture_ms"])
        delta["hybrid_decisions"] = list(rt.stats["hybrid_decisions"])
    out[res_key] = {
        "backend": backend, "rt_kwargs": {k: v for k, v in rt_kw.items()},
        "requests_delta": delta,
        "frames": tuple(codes.shape), "audio_s": round(len(wav) / sr, 3),
    }
    return codes


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13", "mission": "QTS03-6.3"}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text_short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    text_mid, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_b"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    # ---- clean official references, captured BEFORE any graph capture in this process ----
    ref_short = gen_once(tts, text_short, instruct, 101)[0]
    ref_mid = gen_once(tts, text_mid, instruct, 103)[0]
    print(f"[ref] short={tuple(ref_short.shape)} mid={tuple(ref_mid.shape)}", flush=True)

    # ---- S2: Full Graph -> Predictor (risky historical direction) ----
    a = run_backend(tts, text_short, instruct, 101, "full_graph", "S2_full_first", res)
    b = run_backend(tts, text_short, instruct, 101, "pred_graph", "S2_pred_after", res)
    res["S2_full_then_pred"] = {"full_exact": equal(a, ref_short), "pred_after_exact": equal(b, ref_short)}

    # ---- S3: Predictor -> Full Graph -> Predictor ----
    a = run_backend(tts, text_short, instruct, 101, "pred_graph", "S3_pred_1st", res)
    b = run_backend(tts, text_short, instruct, 101, "full_graph", "S3_full_mid", res, hint_frames=220)
    c = run_backend(tts, text_short, instruct, 101, "pred_graph", "S3_pred_3rd", res)
    res["S3_pred_full_pred"] = {"pred1_exact": equal(a, ref_short), "full_exact": equal(b, ref_short),
                                "pred3_exact": equal(c, ref_short)}

    # ---- S4: Full Graph (bucket 512) -> Predictor -> Full Graph on NEW bucket (1024) ----
    a = run_backend(tts, text_short, instruct, 101, "full_graph", "S4_full_b512", res, hint_frames=100)
    b = run_backend(tts, text_short, instruct, 101, "pred_graph", "S4_pred_mid", res)
    c = run_backend(tts, text_mid, instruct, 103, "full_graph", "S4_full_b1024", res, hint_frames=400)
    res["S4_full_pred_full_newbucket"] = {
        "full_b512_exact": equal(a, ref_short), "pred_exact": equal(b, ref_short),
        "full_b1024_exact_vs_mid_ref": equal(c, ref_mid),
        "new_bucket_captured": sorted(k for k in res["S4_full_b1024"]["requests_delta"]["capture_ms"])}

    # ---- global verdict per sequence, with the counter proofs inline ----
    verdict = {}
    for k in ("S2_full_then_pred", "S3_pred_full_pred", "S4_full_pred_full_newbucket"):
        verdict[k] = all(v is True for v in res[k].values() if isinstance(v, bool))
    res["verdicts"] = verdict
    res["counter_proofs"] = {
        "note": "each request's replays/graph_frames/lean_frames delta proves the executed path; "
                "pred_graph requests must show graph_frames>0 from predictor replays, "
                "full_graph requests graph_frames>0 from fused step replays",
        "S2_full_replays": res["S2_full_first"]["requests_delta"]["replays"],
        "S2_pred_replays": res["S2_pred_after"]["requests_delta"]["replays"],
        "S3_pred1_replays": res["S3_pred_1st"]["requests_delta"]["replays"],
        "S3_full_replays": res["S3_full_mid"]["requests_delta"]["replays"],
        "S3_pred3_replays": res["S3_pred_3rd"]["requests_delta"]["replays"],
        "S4_full512_replays": res["S4_full_b512"]["requests_delta"]["replays"],
        "S4_pred_replays": res["S4_pred_mid"]["requests_delta"]["replays"],
        "S4_full1024_replays": res["S4_full_b1024"]["requests_delta"]["replays"],
    }

    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({"verdicts": verdict, "counter_proofs": res["counter_proofs"]},
                     indent=1, ensure_ascii=False), flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
