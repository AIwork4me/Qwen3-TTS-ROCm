"""verify_capacity_boundary.py — QTT-GRAPH-1.1-S / QTS04 exact capacity boundary.

Mission QTS04 requires the REAL verified range, distinguishing: cache capacity bucket,
effective KV length, configured max tokens, actual generated frames. Cells:

  C1  capacity 256 : no real workload fits (minimum vd prompt l0~264 > 256), so with
      exact_max_cap=256 the smallest ladder bucket (512) exceeds the qualified limit ->
      upfront UnsupportedGraph -> whole-request official re-run; must be bit-exact vs
      official same seed. (A cap-256 graph can never serve a real request; documented.)
  C2  capacity 2048 boundary probe (fixed-length, L1-style): vd_long text (l0~860) with
      max_new_tokens=1100 -> l0+frames ~1960 <= 2048 -> served by the cap-2048 exact-attention
      graph; per-frame codes compared to the official fixed-length run (earliest divergence
      recorded). This probes the e2e sampled range kv 878 -> ~1960.
  C3  over-limit (exact_max_cap=1024, needs 2048): upfront capacity fallback -> official
      re-run; must be bit-exact (RNG restored).

Existing historical cells reused (see EXACT_CAPACITY_BOUNDARY.md): 512/1024 e2e (QGC08 B3),
growth==single (r5 L1, kv~878), bucket ladder L1 fixed trajectories 512/1024/2048 (T6/T7),
long Voice Description 999/4000 chars (QGC08 B4), vd_long natural-EOS beyond 2048 = Tier B
non-exact (documented divergence, REJECTED_FROM_BIT_EXACT_CLAIM).

Output: research/QTT-GRAPH-1.1-S/evidence/qts04_capacity_boundary.json (+ .log)
"""
from __future__ import annotations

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
import bench_b0 as b0  # noqa: E402
import bench_h2h as h2h  # noqa: E402
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts04_capacity_boundary.json")


def first_div(a, b):
    x, y = a[:, 0].cpu().tolist(), b[:, 0].cpu().tolist()
    n = min(len(x), len(y))
    return next((i for i in range(n) if x[i] != y[i]), None)


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13", "mission": "QTS04"}
    tts = loader.load("voice-design")
    short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    long_text, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_c_full_regression"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    # ---- C1: qualified limit 256 < smallest fitting bucket (512) -> upfront fallback ---- #
    rt = GraphRuntime(tts, "full_graph", exact_max_cap=256)
    rec_g, wav_g, sr_g, c_g = h2h.run_one(tts, "vd", short, 111, "full_graph", rt=rt, instruct=instruct)
    rec_o, wav_o, sr_o, c_o = h2h.run_one(tts, "vd", short, 111, "official", instruct=instruct)
    res["C1_cap256_prompt_no_fit"] = {
        "prompt_kv_l0": None, "fallbacks": list(rt.stats["fallbacks"]),
        "rng_restored": rt.stats.get("fallback_rng_restored", 0),
        "codes_bit_exact": bool(c_g.shape == c_o.shape and torch.equal(c_g.cpu(), c_o.cpu())),
        "pcm_bit_exact": bool(wav_g.shape == wav_o.shape and (wav_g == wav_o).all()),
        "frames": int(c_g.shape[0]), "wall_s": {"graph_attempt": rec_g["wall_s"], "official": rec_o["wall_s"]},
        "note": "exact_max_cap=256 < smallest fitting bucket 512 (min prompt l0~264 > 256, so a cap-256 graph can "
                "never serve a real request) -> UnsupportedGraph before any replay; whole request re-run officially"}

    # ---- C2: cap-2048 boundary probe, fixed length 1100 frames ---- #
    rt2 = GraphRuntime(tts, "full_graph", hint_frames=1100)
    rec_g2, wav_g2, sr_g2, c_g2 = h2h.run_one(tts, "vd", long_text, 112, "full_graph", rt=rt2,
                                              instruct=instruct, max_new_tokens=1100)
    rec_o2, wav_o2, sr_o2, c_o2 = h2h.run_one(tts, "vd", long_text, 112, "official", instruct=instruct,
                                              max_new_tokens=1100)
    _r0 = next(iter(rt2._runners.values())) if rt2._runners else None
    runner_cap = int(_r0.cap) if _r0 is not None else None
    l0 = int(_r0.l0) if _r0 is not None else None
    div = first_div(c_g2, c_o2)
    res["C2_cap2048_fixed1100"] = {
        "bucket_capacity": runner_cap, "prompt_kv_l0": l0, "generated_frames": int(c_g2.shape[0]),
        "max_observed_kv": (l0 or 0) + int(c_g2.shape[0]),
        "step_attention": dict(rt2.stats["step_attention"]), "replays": rt2.stats["replays"],
        "fallbacks": list(rt2.stats["fallbacks"]), "grows": rt2.stats["grows"],
        "codes_bit_exact": bool(c_g2.shape == c_o2.shape and torch.equal(c_g2.cpu(), c_o2.cpu())),
        "pcm_bit_exact": bool(wav_g2.shape == wav_o2.shape and (wav_g2 == wav_o2).all()),
        "earliest_divergence_frame": div,
        "frames_equal": c_g2.shape == c_o2.shape,
        "wall_s": {"graph": rec_g2["wall_s"], "official": rec_o2["wall_s"]},
        "note": "fixed-length L1-style boundary probe (not natural EOS; not formal perf statistics)"}

    # ---- C3: over-limit capacity -> upfront fallback ---- #
    rt3 = GraphRuntime(tts, "full_graph", hint_frames=1100, exact_max_cap=1024)
    rec_g3, wav_g3, sr_g3, c_g3 = h2h.run_one(tts, "vd", long_text, 113, "full_graph", rt=rt3,
                                              instruct=instruct, max_new_tokens=1100)
    rec_o3, wav_o3, sr_o3, c_o3 = h2h.run_one(tts, "vd", long_text, 113, "official", instruct=instruct,
                                              max_new_tokens=1100)
    res["C3_overlimit_fallback"] = {
        "fallbacks": list(rt3.stats["fallbacks"]), "rng_restored": rt3.stats.get("fallback_rng_restored", 0),
        "codes_bit_exact": bool(c_g3.shape == c_o3.shape and torch.equal(c_g3.cpu(), c_o3.cpu())),
        "pcm_bit_exact": bool(wav_g3.shape == wav_o3.shape and (wav_g3 == wav_o3).all()),
        "wall_s": {"graph_attempt": rec_g3["wall_s"], "official": rec_o3["wall_s"]},
        "note": "needed capacity 2048 > exact_max_cap 1024 -> explicit fallback; output must equal official"}

    res["verdicts"] = {
        "C1_upfront_fallback_exact": res["C1_cap256_prompt_no_fit"]["codes_bit_exact"]
        and res["C1_cap256_prompt_no_fit"]["pcm_bit_exact"],
        "C2_cap2048_bit_exact": res["C2_cap2048_fixed1100"]["codes_bit_exact"],
        "C3_overlimit_fallback_exact": res["C3_overlimit_fallback"]["codes_bit_exact"]
        and res["C3_overlimit_fallback"]["pcm_bit_exact"],
    }
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res["verdicts"], indent=1), flush=True)
    for k in ("C1_cap256_prompt_no_fit", "C2_cap2048_fixed1100", "C3_overlimit_fallback"):
        print(k, json.dumps({kk: vv for kk, vv in res[k].items() if kk != "note"}, ensure_ascii=False), flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
