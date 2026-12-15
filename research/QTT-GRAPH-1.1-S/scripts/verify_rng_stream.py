"""verify_rng_stream.py — QTT-GRAPH-1.1-S / QTS02 Level-3 (RNG stream continuity).

The stability suite (qgc09) reseeds before every request, which cannot exclude stream
pollution hidden behind the reseed. This script tests the stream directly, in ONE process:

  T1 clean continuation     : seed 7001 -> official A (no reseed) -> official B (no reseed)
  T2 post-capture stream    : seed 7001 -> GRAPH A' (capture happens here) -> official B'
                              A' must equal A (bit-exact) AND B' must equal B — i.e. graph
                              capture+replay consumed the philox stream exactly like eager
                              and left nothing behind.
  T3 post-fallback stream   : seed 7002 -> graph request with tiny exact_max_cap (mid-loop
                              fallback, RNG restored) -> official B'' ; control: seed 7002 ->
                              official -> official. B'' must equal the control continuation.

Output: research/QTT-GRAPH-1.1-S/evidence/qts02_rng_stream.json (+ .log)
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
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts02_rng_stream.json")


def gen_codes(tts, text, instruct, **kw):
    """Official-API generation, codec codes only (observer)."""
    box = {}
    dec = tts.model.speech_tokenizer.decode

    @functools.wraps(dec)
    def dec2(*a, **k):
        r = dec(*a, **k)
        items = a[0] if a else k.get("x")
        if items:
            box["codes"] = items[0]["audio_codes"].detach().clone().cpu()
        return r

    tts.model.speech_tokenizer.decode = dec2
    try:
        tts.generate_voice_design(text=text, instruct=instruct, language="auto", **kw)
        return box["codes"]
    finally:
        tts.model.speech_tokenizer.decode = dec


def h(c):
    import hashlib
    return hashlib.sha256(c.numpy().tobytes()).hexdigest()[:16]


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13", "mission": "QTS02-L3-rng-stream"}
    tts = loader.load("voice-design")
    import bench_b0 as b0
    text_short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    # ---- T1: clean official continuation, seed 7001 ---- #
    torch.manual_seed(7001)
    a1 = gen_codes(tts, text_short, instruct)
    a2 = gen_codes(tts, text_short, instruct)          # stream continues, NO reseed
    res["T1_clean"] = {"a1_h": h(a1), "a2_h": h(a2), "a1_frames": tuple(a1.shape), "a2_frames": tuple(a2.shape)}
    print("[T1]", res["T1_clean"], flush=True)

    # ---- T2: same seed, first request through the graph (capture in-loop), then official ---- #
    torch.manual_seed(7001)                                # restart the SAME stream as T1
    with GraphRuntime(tts, "full_graph", hint_frames=220) as rt:
        g1 = gen_codes(tts, text_short, instruct)
        t2_stats = {"replays": rt.stats["replays"], "graph_frames": rt.stats["graph_frames"],
                    "capture_ms": dict(rt.stats["capture_ms"]), "fallbacks": list(rt.stats["fallbacks"])}
    g2 = gen_codes(tts, text_short, instruct)          # official continuation, NO reseed
    res["T2_post_capture"] = {
        "g1_equals_a1_bitexact": bool(g1.shape == a1.shape and torch.equal(g1, a1)),
        "g2_equals_a2_stream_intact": bool(g2.shape == a2.shape and torch.equal(g2, a2)),
        "g2_h": h(g2), "stats": t2_stats}
    print("[T2]", {k: v for k, v in res["T2_post_capture"].items() if k != "stats"}, flush=True)

    # ---- T3: mid-loop fallback stream, seed 7002 vs clean control ---- #
    torch.manual_seed(7002)
    c1 = gen_codes(tts, text_short, instruct)
    c2 = gen_codes(tts, text_short, instruct)          # clean continuation reference
    torch.manual_seed(7002)                            # restart the SAME stream
    with GraphRuntime(tts, "full_graph", exact_max_cap=512, hint_frames=20) as rt:
        f1 = gen_codes(tts, text_short, instruct)      # mid-loop fallback -> official re-run
        t3_stats = {"fallbacks": list(rt.stats["fallbacks"]),
                    "rng_restored": rt.stats.get("fallback_rng_restored", 0),
                    "graph_frames": rt.stats["graph_frames"], "replays": rt.stats["replays"]}
    f2 = gen_codes(tts, text_short, instruct)          # official continuation after fallback
    res["T3_post_fallback"] = {
        "f1_equals_c1_bitexact": bool(f1.shape == c1.shape and torch.equal(f1, c1)),
        "f2_equals_c2_stream_intact": bool(f2.shape == c2.shape and torch.equal(f2, c2)),
        "f2_h": h(f2), "c2_h": h(c2), "stats": t3_stats}
    print("[T3]", {k: v for k, v in res["T3_post_fallback"].items() if k != "stats"}, flush=True)

    res["verdict"] = {
        "capture_does_not_perturb_stream": res["T2_post_capture"]["g1_equals_a1_bitexact"]
        and res["T2_post_capture"]["g2_equals_a2_stream_intact"],
        "fallback_does_not_perturb_stream": res["T3_post_fallback"]["f1_equals_c1_bitexact"]
        and res["T3_post_fallback"]["f2_equals_c2_stream_intact"],
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res["verdict"], indent=1), flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
