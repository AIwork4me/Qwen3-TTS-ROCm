#!/usr/bin/env python
"""r3_stop_probe.py - QTT-GRAPH-1.2 / R3-01 addendum: what actually stopped the generation?

Wraps the talker's generate() around one frozen-reference generation and records the raw token
stream the talker produced (length, last token, presence of the codec EOS id 2150). This
separates "the 227 codec frames are the whole model output" from "227 frames are the valid
frames and the 228th talker token was EOS, which the speech tokenizer drops".

One cold process, one backend.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
M10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, M10); sys.path.insert(0, os.path.join(M10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference", "runs"))
LABEL = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}
EOS = 2150


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(LABEL))
    ap.add_argument("--tag", default="stop1")
    a = ap.parse_args()
    from qwen3_tts_rocm import loader
    import torch
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention

    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    rt = None if a.backend == "official" else GraphRuntime(tts, a.backend)
    if rt is not None:
        rt.install()
    tk = tts.model.talker
    box = {}
    orig = tk.generate

    def wrap(*x, **k):
        out = orig(*x, **k)
        try:
            seq = out.sequences if hasattr(out, "sequences") else out
            box["seq"] = seq.detach().clone()
        except Exception as e:  # noqa: BLE001
            box["err"] = str(e)
        return out

    tk.generate = wrap
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]
    try:
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, a.backend, rt=rt, instruct=instruct)
    finally:
        if rt is not None:
            rt.remove()
        tk.generate = orig
    seq = box.get("seq")
    res = {"schema": "qtt-graph-1.2/stop-probe/1.0", "backend": a.backend, "label": LABEL[a.backend],
           "tag": a.tag, "frames_codes": r["frames"], "audio_s": r["audio_s"],
           "codes_sha256": r["codes_sha256"], "wall_s": r["wall_s"],
           "talker_tokens": (int(seq.shape[1]) if seq is not None else None),
           "talker_last_token": (int(seq[0, -1]) if seq is not None else None),
           "talker_eos_positions": ([int(i) for i in (seq[0] == EOS).nonzero().flatten().tolist()]
                                    if seq is not None else None),
           "talker_tail": ([int(x) for x in seq[0, -8:].tolist()] if seq is not None else None),
           "platform": str(plat), "torch": torch.__version__,
           "generated_at": datetime.now().isoformat(timespec="seconds")}
    p = os.path.join(OUT, f"stop_{a.backend}_{a.tag}.json")
    json.dump(res, open(p, "w", encoding="utf-8"), indent=1)
    print(json.dumps(res, indent=1))
    sys.stdout.flush(); os._exit(0)


if __name__ == "__main__":
    sys.exit(main())
