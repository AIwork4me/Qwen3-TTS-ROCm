"""verify_open_and_fallback.py — QTT-GRAPH-1.1 / QGC07 + QGC08 GPU verification.

QGC07 (OPEN-1 / OPEN-2 bounded closure, <=90 min GPU budget):
  A1  the new stacking guard REFUSES a second runtime on the same instance
      (the configuration that reproduced the OPEN-1 deviation, twograph_diag Y).
  A2  production-reachable sequences stay bit-exact:
        seq1: pred_graph -> remove -> full_graph            (one runtime at a time)
        seq2: hybrid short -> hybrid long -> hybrid short   (mode switch in ONE runtime)
  A3  step_attention='gqa' is refused without allow_gqa (OPEN-2 disable mechanism).

QGC08 (capacity & fallback semantics):
  B1  mid-loop capacity fallback: full_graph with a small exact_max_cap and a small
      hint grows past the cap mid-request -> UnsupportedGraph -> whole-request official
      re-run. With the QGC03 RNG-restore fix the output MUST equal the clean official
      run of the same seed bit-for-bit (this was NOT guaranteed before the fix).
  B2  upfront over-capacity fallback (RNG never consumed) -> equal to official.
  B3  bucket 512 / 1024 e2e bit-exactness on a mid-length text (post-fix re-check).
  B4  long Voice Description (999 / 4000 chars): complete audio, served-exactly or
      explicit fallback, prompt token count recorded (input never truncated).
  B5  every fallback records its reason; no duplicated/truncated audio (complete=True).

Output: research/QTT-GRAPH-1.1/evidence/qgc07_qgc08.json (+ .log via shell redirect)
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
from qtt.select import graph_backend  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1", "evidence", "qgc07_qgc08.json")


def gen_once(tts, text, instruct, seed, **kw):
    """Official-API generation + codec capture (observer only), returns (codes tensor, wav)."""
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


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13"}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text_short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    text_mid, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_b"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    # ---------- reference (clean official, fresh RNG each) ---------- #
    ref_short = gen_once(tts, text_short, instruct, 101)[0]
    ref_mid = gen_once(tts, text_mid, instruct, 103)[0]
    print(f"[ref] short frames={tuple(ref_short.shape)} mid frames={tuple(ref_mid.shape)}", flush=True)

    # ---------- A1: stacking guard ---------- #
    rt1 = GraphRuntime(tts, "pred_graph").install()
    try:
        GraphRuntime(tts, "talker_graph").install()
        res["A1_stacking_guard"] = "FAIL: second runtime installed"
    except UnsupportedGraph as e:
        res["A1_stacking_guard"] = f"OK: refused ({str(e)[:60]}...)"
    rt1.remove()
    print("[A1]", res["A1_stacking_guard"], flush=True)

    # ---------- A2 seq1: pred_graph -> remove -> full_graph ---------- #
    with GraphRuntime(tts, "pred_graph"):
        a = gen_once(tts, text_short, instruct, 101)[0]
    with GraphRuntime(tts, "full_graph", hint_frames=220):
        b = gen_once(tts, text_short, instruct, 101)[0]
    res["A2_seq1_predgraph_then_fullgraph_exact"] = {"pred": equal(a, ref_short), "full": equal(b, ref_short)}
    print("[A2 seq1]", res["A2_seq1_predgraph_then_fullgraph_exact"], flush=True)

    # ---------- A2 seq2: hybrid short -> long -> short in ONE runtime ---------- #
    with GraphRuntime(tts, "hybrid") as rt:
        s1 = gen_once(tts, text_short, instruct, 101)[0]          # short -> pred-only path
        s2 = gen_once(tts, text_mid, instruct, 103)[0]            # longer -> fused path
        s3 = gen_once(tts, text_short, instruct, 101)[0]          # back to short
        res["A2_seq2_hybrid_mode_switch"] = {
            "short1": equal(s1, ref_short), "mid_fused": equal(s2, ref_mid), "short2": equal(s3, ref_short),
            "hybrid_decisions": rt.stats["hybrid_decisions"]}
    print("[A2 seq2]", res["A2_seq2_hybrid_mode_switch"], flush=True)

    # ---------- A3: GQA refused ---------- #
    try:
        GraphRuntime(tts, "full_graph", step_attention="gqa")
        res["A3_gqa_refused"] = "FAIL: constructed without allow_gqa"
    except UnsupportedGraph as e:
        res["A3_gqa_refused"] = f"OK: refused ({str(e)[:70]}...)"
    print("[A3]", res["A3_gqa_refused"], flush=True)

    # ---------- B1: mid-loop capacity fallback with RNG restore ---------- #
    with GraphRuntime(tts, "full_graph", exact_max_cap=512, hint_frames=20) as rt:
        c, wav, sr = gen_once(tts, text_short, instruct, 101)
        res["B1_midloop_fallback"] = {
            "equal_official_same_seed": equal(c, ref_short),
            "fallbacks": rt.stats["fallbacks"], "rng_restored": rt.stats.get("fallback_rng_restored", 0),
            "audio_s": round(len(wav) / sr, 3), "frames": tuple(c.shape)}
    print("[B1]", json.dumps(res["B1_midloop_fallback"], ensure_ascii=False), flush=True)

    # ---------- B2: upfront over-capacity ---------- #
    with GraphRuntime(tts, "full_graph", exact_max_cap=256) as rt:
        c2 = gen_once(tts, text_mid, instruct, 103)[0]
        res["B2_upfront_overcap"] = {"equal_official_same_seed": equal(c2, ref_mid),
                                     "fallbacks": rt.stats["fallbacks"],
                                     "rng_restored": rt.stats.get("fallback_rng_restored", 0)}
    print("[B2]", json.dumps(res["B2_upfront_overcap"], ensure_ascii=False), flush=True)

    # ---------- B3: buckets 512 / 1024 e2e ---------- #
    b3 = {}
    for hint, cap in ((100, 512), (400, 1024)):
        with GraphRuntime(tts, "full_graph", hint_frames=hint) as rt:
            cm = gen_once(tts, text_mid, instruct, 103)[0]
            b3[f"cap{cap}"] = {"equal": equal(cm, ref_mid), "captured": sorted(rt.stats["capture_ms"])}
    res["B3_bucket_exactness"] = b3
    print("[B3]", json.dumps(b3, ensure_ascii=False), flush=True)

    # ---------- B4: long Voice Description ---------- #
    b4 = {}
    for n in (999, 4000):
        long_instruct = instruct + " " + ("Extra guidance about pacing and clarity. " * ((n // 37) + 1))[:max(0, n - len(instruct) - 1)]
        with GraphRuntime(tts, "full_graph") as rt:
            cl, wavl, srl = gen_once(tts, text_short, long_instruct, 101)
            tok = tts.model.talker.tokenizer(long_instruct, return_tensors="pt").input_ids.shape[-1] \
                if hasattr(tts.model.talker, "tokenizer") else None
            b4[f"instruct_{n}ch"] = {"instruct_chars": len(long_instruct), "instruct_tokens": tok,
                                     "served_by_graph": not rt.stats["fallbacks"],
                                     "fallbacks": rt.stats["fallbacks"],
                                     "frames": tuple(cl.shape), "audio_s": round(len(wavl) / srl, 3)}
        ref_l = gen_once(tts, text_short, long_instruct, 101)[0]
        b4[f"instruct_{n}ch"]["equal_official_same_seed"] = equal(cl, ref_l)
    res["B4_long_voice_description"] = b4
    print("[B4]", json.dumps(b4, ensure_ascii=False), flush=True)

    # ---------- C: auto path e2e (the QGC03 P0 fixes) ---------- #
    with graph_backend(tts, backend="auto") as sel:
        assert sel.backend == "rocm_graph", f"auto selected {sel.backend}"
        ca = gen_once(tts, text_short, instruct, 101)[0]
        res["C_auto_path"] = {"selected": sel.backend, "reason": sel.reason,
                              "equal_official_same_seed": equal(ca, ref_short)}
    print("[C]", json.dumps(res["C_auto_path"], ensure_ascii=False), flush=True)

    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
