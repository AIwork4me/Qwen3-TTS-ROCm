"""verify_f2_long.py — QTT-GRAPH-1.1-S / QTS04 §7.4 bounded probe: F2 (predictor graph only,
official dynamic-cache talker) on the long text, reported SEPARATELY from F4's 3x claim.

F2 keeps the talker on the official eager path with the official DynamicCache, so the wide-kv
bucket mechanism that made F4 non-exact on vd_long does not exist here. One bounded check:
vd_long text (natural EOS, ~2470 frames), seed 104, F2 vs official, codes + PCM.

Output: research/QTT-GRAPH-1.1-S/evidence/qts04_f2_long.json (+ .log)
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

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence", "qts04_f2_long.json")


def main() -> int:
    res = {"platform": ensure_runnable_attention(), "ts": "2026-12-13",
           "scenario": "vd_long (new_text_c_full_regression), natural EOS, seed 104, max_new_tokens default 2048... "
                       "NOTE official default caps at 2048; the R1 long runs used 4096 explicitly, mirrored here.",
           "max_new_tokens": 4096}
    tts = loader.load("voice-design")
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["new_text_c_full_regression"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    rt = GraphRuntime(tts, "pred_graph")
    rec_g, wav_g, sr_g, c_g = h2h.run_one(tts, "vd", text, 104, "pred_graph", rt=rt, instruct=instruct,
                                          max_new_tokens=4096)
    rec_o, wav_o, sr_o, c_o = h2h.run_one(tts, "vd", text, 104, "official", instruct=instruct,
                                          max_new_tokens=4096)
    x, y = c_g[:, 0].cpu().tolist(), c_o[:, 0].cpu().tolist()
    div = next((i for i in range(min(len(x), len(y))) if x[i] != y[i]), None)
    res["result"] = {
        "f2_frames": int(c_g.shape[0]), "official_frames": int(c_o.shape[0]),
        "codes_bit_exact": bool(c_g.shape == c_o.shape and torch.equal(c_g.cpu(), c_o.cpu())),
        "pcm_bit_exact": bool(wav_g.shape == wav_o.shape and np.array_equal(wav_g, wav_o)),
        "earliest_divergence_frame": div,
        "replays": rt.stats["replays"], "fallbacks": list(rt.stats["fallbacks"]),
        "wall_s": {"f2": rec_g["wall_s"], "official": rec_o["wall_s"]},
        "speedup": round(rec_o["wall_s"] / rec_g["wall_s"], 3),
        "audio_s": {"f2": rec_g["audio_s"], "official": rec_o["audio_s"]},
        "codes_sha256": {"f2": rec_g["codes_sha256"], "official": rec_o["codes_sha256"]},
        "pcm_sha256": {"f2": rec_g["pcm_sha256"], "official": rec_o["pcm_sha256"]},
    }
    res["verdict"] = "F2_LONG_BIT_EXACT" if (res["result"]["codes_bit_exact"] and res["result"]["pcm_bit_exact"]) \
        else "F2_LONG_NOT_BIT_EXACT"
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps(res["result"], indent=1, ensure_ascii=False), flush=True)
    print("VERDICT:", res["verdict"], flush=True)
    print("written", OUT, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
