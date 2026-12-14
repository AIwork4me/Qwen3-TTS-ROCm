#!/usr/bin/env python
"""r3_ref_run.py - QTT-GRAPH-1.2 / R3-01 reference qualification: ONE generation in ONE cold process.

Frozen workload (QTT-REFERENCE-CURRENT-R3-V1):
  model      Qwen3-TTS-12Hz-1.7B-VoiceDesign (local snapshot)
  scenario   vd_short -> texts.casting_short_vd (F01 pronunciation dict applied)
  instruct   voice_description_v4_0
  seed       101, dtype bfloat16, attention official SDPA MATH, official sampling defaults

It records the timing marks the mission's capture controller needs (MODEL_READY,
GENERATION_START/END) and the identity artefacts (codes .npy, pcm .npy, sha256, frames,
EOS count, sampling snapshot, model file hashes).

Usage:
  .venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_ref_run.py --backend official --tag o1
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION10 = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION10)
sys.path.insert(0, os.path.join(MISSION10, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

OUT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "reference", "runs"))
BACKENDS = {"official": "B1", "static_eager": "F1", "pred_graph": "F2", "full_graph": "F4"}
EOS = 2150


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


def hard_exit(code):
    """Leave the process immediately (ROCm teardown on Windows can hang after the work is
    done and the result already flushed; the exit code is still meaningful)."""
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code)


def sampling_snapshot(tts):
    snap = {}
    gc = getattr(tts.model, "generation_config", None)
    if gc is not None:
        try:
            d = gc.to_dict()
        except Exception:
            d = {}
        keys = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty", "max_new_tokens",
                "max_length", "num_beams", "guidance_scale", "eos_token_id", "pad_token_id",
                "subtalker_dosample", "subtalker_temperature", "subtalker_top_p", "subtalker_top_k",
                "predictor_temperature", "predictor_top_p", "predictor_top_k",
                "predictor_repetition_penalty", "predictor_dosample")
        snap["generation_config"] = {k: d.get(k) for k in keys if k in d}
    snap["attn_implementation"] = str(getattr(tts.model.config, "_attn_implementation", None))
    snap["text_config_attn"] = str(getattr(getattr(tts.model.config, "text_config", None),
                                           "_attn_implementation", None))
    snap["dtype"] = str(getattr(tts.model, "dtype", None))
    snap["model_id"] = str(getattr(tts.model.config, "_name_or_path", None))
    snap["tts_model_type"] = str(getattr(tts.model, "tts_model_type", None))
    snap["num_code_groups"] = int(tts.model.talker.config.num_code_groups)
    snap["hidden_size"] = int(tts.model.talker.config.hidden_size)
    try:
        snap["talker_text_hidden"] = int(tts.model.talker.config.text_config.hidden_size)
    except Exception:
        snap["talker_text_hidden"] = None
    return snap


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True, choices=sorted(BACKENDS))
    ap.add_argument("--tag", default="o1")
    ap.add_argument("--gens", type=int, default=1)
    ap.add_argument("--note", default="")
    ap.add_argument("--dump", action="store_true", help="write codes/pcm .npy next to the json")
    ap.add_argument("--ready-file", default="")
    ap.add_argument("--go-file", default="")
    a = ap.parse_args()

    backend, label = a.backend, BACKENDS[a.backend]
    t_proc = time.perf_counter()
    mark(f"CLI_PROCESS_START backend={backend} label={label} tag={a.tag} pid={os.getpid()}")

    from qwen3_tts_rocm import loader
    import numpy as np
    import torch
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention

    t0 = time.perf_counter()
    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    load_s = round(time.perf_counter() - t0, 2)
    mark(f"MODEL_LOADED load_s={load_s}")

    rt = None if backend == "official" else GraphRuntime(tts, backend)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    out = {"schema": "qtt-graph-1.2/reference-run/1.0",
           "experiment": "QTT-GRAPH-1.2-R3",
           "backend": backend, "label": label, "tag": a.tag, "pid": os.getpid(),
           "started_at": datetime.now().isoformat(timespec="seconds"), "note": a.note,
           "platform": str(plat), "load_s": load_s,
           "workload": {"scenario": "vd_short", "seed": 101, "text_key": "casting_short_vd",
                        "instruct_key": "voice_description_v4_0", "dtype": "bfloat16",
                        "attn": "sdpa_math", "language": "auto",
                        "max_new_tokens": "official default"},
           "sampling": sampling_snapshot(tts),
           "torch": torch.__version__, "hip": torch.version.hip,
           "gpu": torch.cuda.get_device_name(0), "records": []}

    if a.ready_file:
        with open(a.ready_file, "w", encoding="utf-8") as f:
            f.write(json.dumps({"pid": os.getpid(), "t": time.time(), "backend": backend}))
        mark(f"MODEL_READY ready_file={a.ready_file} waiting for go_file={a.go_file!r}")
        while a.go_file and not os.path.exists(a.go_file):
            time.sleep(0.005)
        mark("GENERATION_START (barrier released)")

    for i in range(a.gens):
        tg = time.perf_counter()
        mark(f"GENERATION_START gen={i}")
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, backend, rt=rt, instruct=instruct)
        mark(f"GENERATION_END gen={i} wall_s={r['wall_s']}")
        r.update({"tag": f"{a.tag}_g{i}", "gen_index": i,
                  "t_gen_start_s": round(tg - t_proc, 3)})
        # extra identity artefacts
        ca = codes.contiguous().cpu().numpy()
        r["codes_dtype"] = str(codes.dtype)
        r["codes_tensor_shape"] = list(codes.shape)
        r["codes_first_frame"] = [int(x) for x in ca[0].tolist()]
        r["codes_last_frame"] = [int(x) for x in ca[-1].tolist()]
        r["eos_positions"] = [int(x) for x in np.nonzero(ca[:, 0] == EOS)[0].tolist()]
        r["frames_eq_cap_minus_1"] = bool(r["frames"] == int(r["max_new_tokens_effective"]) - 1)
        r["pcm_len_samples"] = int(len(wav))
        r["codes_unique_cb0"] = int(len(set(ca[:, 0].tolist())))
        if a.dump:
            os.makedirs(OUT, exist_ok=True)
            np.save(os.path.join(OUT, f"{backend}_{a.tag}_codes.npy"), ca)
            np.save(os.path.join(OUT, f"{backend}_{a.tag}_pcm.npy"), np.asarray(wav, dtype=np.float32))
        out["records"].append(r)
        if rt is not None:
            st = rt.stats
            mark(f"STATS gen={i} replays={st.get('replays')} graph_frames={st.get('graph_frames')} "
                 f"eager_frames={st.get('eager_frames')} grows={st.get('grows')} "
                 f"fallbacks={len(st.get('fallbacks', []))} capture_ms={st.get('capture_ms')}")
        mark(f"GEN_RESULT frames={r['frames']} eos={r['eos_in_codes']} audio_s={r['audio_s']} "
             f"codes={r['codes_sha256'][:16]} pcm={r['pcm_sha256'][:16]}")

    if rt is not None:
        out["runtime_stats"] = {k: json.loads(json.dumps(v, default=str))
                                for k, v in rt.stats.items() if k != "fallbacks"}
        out["runtime_fallbacks"] = [str(x) for x in rt.stats.get("fallbacks", [])]

    out["finished_at"] = datetime.now().isoformat(timespec="seconds")
    out["process_wall_s"] = round(time.perf_counter() - t_proc, 2)
    os.makedirs(OUT, exist_ok=True)
    p = os.path.join(OUT, f"ref_{backend}_{a.tag}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, default=str)
    mark(f"WROTE {os.path.relpath(p, REPO)} process_wall_s={out['process_wall_s']}")
    hard_exit(0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
