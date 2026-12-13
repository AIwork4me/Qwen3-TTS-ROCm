"""verify_l2_gate.py — QTT-GRAPH-1.1-S / QTS03 §6.1 focused re-run of the L2 fallback gate.

The historical evidence/r5/verify_sampling.json L2 record was a FALSE PASS: the old verdict
required only "a fallback occurred AND complete audio" while `output_equals_official` was
false. verify_sampling.py is fixed (strict L2 verdict); this script re-runs ONLY the L2
scenario on the current runtime (which restores the RNG before the official re-run) under
the STRICT gate:

  PASS requires: fallback occurred + reason accurate + codes == official + PCM == official
                 + frames/EOS equal (completion semantics) + both complete.

Output: research/QTT-GRAPH-1.1-S/evidence/qts03_l2_gate.json (+ .log)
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
import numpy as np  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
import bench_b0 as b0  # noqa: E402
import bench_h2h as h2h  # noqa: E402
from qtt import GraphRuntime, ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts03_l2_gate.json")


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13",
           "scenario": "identical to evidence/r5 verify_sampling L2: full_graph, buckets=(384,512,...), "
                       "initial_frames=16, exact_max_cap=384, text=casting_short_vd, seed 301, frames=300"}
    tts = loader.load("voice-design")
    short, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    rt_l = GraphRuntime(tts, "full_graph", buckets=(384, 512, 1024, 2048, 4096, 8192), initial_frames=16,
                        exact_max_cap=384)
    rec_g, wav_g, sr_g, codes_g = h2h.run_one(tts, "vd", short, 301, "full_graph", rt=rt_l, instruct=instruct,
                                              max_new_tokens=300)
    rec_o, wav_o, sr_o, codes_o = h2h.run_one(tts, "vd", short, 301, "official", instruct=instruct,
                                              max_new_tokens=300)
    res["strict_checks"] = {
        "fallback_occurred": len(rt_l.stats["fallbacks"]) > 0,
        "fallback_reason_accurate": all("exceeds the exact-attention graph limit" in f
                                        for f in rt_l.stats["fallbacks"]),
        "fallback_reasons": list(rt_l.stats["fallbacks"]),
        "rng_restored": rt_l.stats.get("fallback_rng_restored", 0),
        "graph_frames_before_fallback": rt_l.stats["graph_frames"],
        "codes_bit_exact": bool(codes_g.shape == codes_o.shape and torch.equal(codes_g.cpu(), codes_o.cpu())),
        "pcm_bit_exact": bool(wav_g.shape == wav_o.shape and np.array_equal(wav_g, wav_o)),
        "sr_equal": sr_g == sr_o,
        "frames_equal": rec_g["frames"] == rec_o["frames"],
        "eos_in_codes_equal": rec_g["eos_in_codes"] == rec_o["eos_in_codes"],
        "both_complete_natural": bool(rec_g["complete"] and rec_o["complete"]),
        "wall_s": {"graph_with_fallback": rec_g["wall_s"], "official": rec_o["wall_s"]},
        "audio_s": {"graph_with_fallback": rec_g["audio_s"], "official": rec_o["audio_s"]},
        "codes_sha256": {"graph": rec_g["codes_sha256"], "official": rec_o["codes_sha256"]},
        "pcm_sha256": {"graph": rec_g["pcm_sha256"], "official": rec_o["pcm_sha256"]},
    }
    res["verdict_L2_strict"] = all(v for k, v in res["strict_checks"].items()
                                   if isinstance(v, bool))
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res["strict_checks"].items() if not isinstance(v, dict)}, indent=1), flush=True)
    print("L2 STRICT VERDICT:", res["verdict_L2_strict"], flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
