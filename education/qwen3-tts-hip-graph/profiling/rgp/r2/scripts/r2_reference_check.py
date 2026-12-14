#!/usr/bin/env python
"""r2_reference_check.py — ONE frozen-reference generation in ONE fresh process.

QTT-GRAPH-1.1-RGP-R2 / R2-01. Exactly one backend per process so that every
data point is an independent process. Workload is byte-for-byte the frozen
QTT-GRAPH-1.0/1.1 reference:

  model            Qwen3-TTS-12Hz-1.7B-VoiceDesign (original snapshot)
  scenario         vd_short  -> texts.casting_short_vd (pronunciation dict applied)
  instruct         voice_description_v4_0
  seed             101
  dtype            bfloat16
  attention        official SDPA MATH (ensure_runnable_attention)
  sampling         official defaults (no gen_kw override)
  reference        frames 217, natural EOS, codes/pcm sha256 as in REF below

Backends (mission naming):
  official      -> B1  untouched official path  (rt=None)
  static_eager  -> F1  StaticCache + mask control step, NO graph
  pred_graph    -> F2  predictor loop captured
  full_graph    -> F4  predictor + talker step in ONE graph

Usage:
  .venv/Scripts/python.exe research/QTT-GRAPH-1.1-RGP-R2/scripts/r2_reference_check.py \
      --backend official --tag c01
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

REF = {"codes_sha256": "6fdf78311d57e67ac02c926a8efd1d5a6be27fcad3ba477d9f1bb68bece5f99d",
       "pcm_sha256": "6c18ca46a05a1cf652a63316a09df353f881f69d0edae4b377b78c90781a469f",
       "frames": 217}

BACKENDS = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "logs")


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


def hard_exit(code):
    sys.stdout.flush()
    sys.stderr.flush()
    os.kill(os.getpid(), signal.SIGTERM)


def sampling_snapshot(tts):
    """Actual sampling configuration in force (not assumed)."""
    snap = {}
    for path, obj in (("model.generation_config", getattr(tts.model, "generation_config", None)),):
        if obj is None:
            continue
        try:
            d = obj.to_dict()
        except Exception:
            continue
        keys = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens",
                "num_beams", "guidance_scale", "subtalker_dosample", "subtalker_temperature",
                "subtalker_top_p", "subtalker_top_k", "predictor_temperature", "predictor_top_p",
                "predictor_top_k", "predictor_repetition_penalty", "predictor_dosample")
        snap[path] = {k: d.get(k) for k in keys if k in d}
    try:
        snap["attn_implementation"] = str(getattr(tts.model.config, "_attn_implementation", None))
        snap["text_config_attn"] = str(getattr(getattr(tts.model.config, "text_config", None),
                                               "_attn_implementation", None))
        snap["dtype"] = str(getattr(tts.model, "dtype", None))
        snap["model_id"] = str(getattr(tts.model.config, "_name_or_path", None))
    except Exception:
        pass
    return snap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--tag", default="c01")
    ap.add_argument("--gens", type=int, default=1)
    ap.add_argument("--note", default="")
    a = ap.parse_args()

    backend, label = a.backend, BACKENDS[a.backend]
    mark(f"BEGIN backend={backend} label={label} tag={a.tag} pid={os.getpid()}")

    from qwen3_tts_rocm import loader
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention

    t0 = time.perf_counter()
    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    load_s = round(time.perf_counter() - t0, 2)
    mark(f"LOADED platform={plat} load_s={load_s}")

    rt = None if backend == "official" else GraphRuntime(tts, backend)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])

    out = {"schema": "qtt-rgp-r2/reference-check/1.0",
           "backend": backend, "label": label, "tag": a.tag, "pid": os.getpid(),
           "started_at": datetime.now().isoformat(timespec="seconds"),
           "note": a.note, "platform": str(plat), "load_s": load_s,
           "workload": {"scenario": "vd_short", "seed": 101,
                        "text_key": "casting_short_vd",
                        "instruct_key": "voice_description_v4_0",
                        "dtype": "bfloat16", "attn": "sdpa_math",
                        "max_new_tokens": "official default (2048)"},
           "sampling": sampling_snapshot(tts),
           "reference": REF, "records": []}

    for i in range(a.gens):
        tag = f"{a.tag}_g{i}"
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, backend, rt=rt,
                                        instruct=b0.ASSETS["voice_description_v4_0"])
        ok_c = r["codes_sha256"] == REF["codes_sha256"]
        ok_p = r["pcm_sha256"] == REF["pcm_sha256"]
        ok_f = r["frames"] == REF["frames"]
        r.update({"tag": tag, "codes_match_ref": ok_c, "pcm_match_ref": ok_p,
                  "frames_match_ref": ok_f,
                  "bit_exact": bool(ok_c and ok_p and ok_f)})
        out["records"].append(r)
        mark(f"GEN {tag}: wall={r['wall_s']}s frames={r['frames']} eos={r['eos_in_codes']} "
             f"codes={'OK' if ok_c else r['codes_sha256'][:12]} "
             f"pcm={'OK' if ok_p else r['pcm_sha256'][:12]} bitexact={r['bit_exact']}")
        if rt is not None:
            st = rt.stats
            mark(f"STATS {tag}: requests={st.get('requests')} replays={st.get('replays')} "
                 f"fallbacks={len(st.get('fallbacks', []))} grows={st.get('grows')}")

    if rt is not None:
        out["runtime_stats"] = {k: v for k, v in rt.stats.items() if k != "fallbacks"}
        out["runtime_fallbacks"] = [str(x) for x in rt.stats.get("fallbacks", [])]

    out["all_bit_exact"] = all(r["bit_exact"] for r in out["records"])
    out["verdict"] = "MATCH" if out["all_bit_exact"] else "DRIFT"
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"ref_{backend}_{a.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    mark(f"VERDICT {label}/{a.tag} = {out['verdict']}  -> {os.path.relpath(p, REPO)}")
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
