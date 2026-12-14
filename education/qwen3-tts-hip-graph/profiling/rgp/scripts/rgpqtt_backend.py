#!/usr/bin/env python
"""rgpqtt_backend.py — RGP02 profiling harness for one Qwen3-TTS backend.

One process = one backend, mirroring the QTT-GRAPH-1.1-S cold-process protocol:
  voice-design, vd_short (casting_short_vd), seed 101, BF16, SDPA MATH,
  checkpoint-default sampling, natural EOS.

Flow:
  1. load model, ensure platform (SDPA MATH), build GraphRuntime (non-official)
  2. WARMUP generation (seed 101) — poller thread samples rt.stats counters
     at ~5 ms to measure decode_start_offset and decode_span
  3. busy-wait until the scheduled gen2 start so that the RDP auto-capture
     (which arms at CLI_start + delay, in a no-dispatch zone) triggers inside
     gen2 decode near frame 30
  4. PROFILED generation 2 (seed 101) — must reproduce the frozen PR#7
     reference hashes bit-exactly (codes 6fdf7831..., pcm 6c18ca46...)
  5. settle window (no dispatches; capture must close), JSON record, hard_exit

Usage:
  python rgpqtt_backend.py <backend> <T_arm_unix> <out_json>
    backend: official | static_eager | pred_graph | full_graph
    T_arm_unix: unix epoch seconds when the RDP capture arms (= CLI start + delay)
"""
import json
import os
import sys
import threading
import time
from datetime import datetime

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

BACKEND = sys.argv[1]
T_ARM = float(sys.argv[2])          # unix seconds when RDP capture arms
OUT_JSON = sys.argv[3]
TARGET_FRAME = 30                   # capture should trigger near decode frame 30
SETTLE_S = 12

# frozen PR#7 reference (audio/representative_pair_manifest.json + demo_generation.json q0)
REF = {"codes_sha256": "6fdf78311d57e67ac02c926a8efd1d5a6be27fcad3ba477d9f1bb68bece5f99d",
       "pcm_sha256": "6c18ca46a05a1cf652a63316a09df353f881f69d0edae4b377b78c90781a469f",
       "frames": 217, "sr": 24000}


def mark(msg):
    print(f"[{datetime.now().isoformat(timespec='milliseconds')}] {msg}", flush=True)


def main():
    import numpy as np
    import torch
    from qwen3_tts_rocm import loader
    import bench_b0 as b0
    import bench_h2h as h2h
    from qtt import GraphRuntime, ensure_runnable_attention, hard_exit

    rec = {"schema": "qtt-rgp/backend-profile/1.0", "backend": BACKEND,
           "target_frame": TARGET_FRAME, "t_arm_unix": T_ARM,
           "ref": REF, "seed": 101, "scenario": "vd_short"}
    if T_ARM < time.time() + 60:
        mark(f"FATAL t_arm too soon ({T_ARM - time.time():.0f}s from now; need >=60s for load+warmup)")
        hard_exit(2)
    mark(f"BEGIN backend={BACKEND} t_arm={T_ARM:.1f} (in {T_ARM - time.time():.0f}s)")

    t0 = time.perf_counter()
    tts = loader.load("voice-design")
    plat = ensure_runnable_attention()
    rec["load_s"] = round(time.perf_counter() - t0, 2)
    rec["platform"] = plat
    rec["torch"] = torch.__version__
    rec["hip"] = torch.version.hip
    rec["gpu"] = torch.cuda.get_device_name(0)
    mark(f"MODEL_LOADED load_s={rec['load_s']}")

    rt = None
    if BACKEND != "official":
        rt = GraphRuntime(tts, BACKEND)
    text = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])

    # ---- poller thread: sample runtime frame counters + wall clock ----
    samples = []
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            n = time.time()
            if rt is not None:
                samples.append((round(n, 4), int(rt.stats["graph_frames"]),
                                int(rt.stats["lean_frames"]), int(rt.stats["replays"])))
            else:
                samples.append((round(n, 4), -1, -1, -1))
            stop.wait(0.005)

    threading.Thread(target=poll, daemon=True).start()

    def gen_record(tag):
        r, wav, sr, codes = h2h.run_one(tts, "vd", text, 101, BACKEND, rt=rt,
                                        instruct=b0.ASSETS["voice_description_v4_0"])
        r["tag"] = tag
        r["codes_match_ref"] = bool(r["codes_sha256"] == REF["codes_sha256"])
        r["pcm_match_ref"] = bool(r["pcm_sha256"] == REF["pcm_sha256"])
        r["eos_natural"] = bool(r["eos_in_codes"] >= 1 and r["last_cb0"] == 2150)
        mark(f"GEN_DONE {tag} wall={r['wall_s']}s frames={r['frames']} "
             f"codes_ok={r['codes_match_ref']} pcm_ok={r['pcm_match_ref']} "
             f"eos={r['eos_in_codes']} replays={r['runtime']['replays'] if r['runtime'] else 'NA'} "
             f"fallbacks={len(r['runtime']['fallbacks']) if r['runtime'] else 0}")
        return r

    # ---- warmup generation ----
    t_w = time.time()
    rec["warmup"] = gen_record("warmup")

    # decode-phase stats from poller samples (first/last counter increment)
    if rt is not None:
        cnt0 = rec["warmup"]["runtime"]["replays"] + rec["warmup"]["runtime"]["graph_frames"] \
            + rec["warmup"]["runtime"]["lean_frames"]
        inc = [s for s in samples if s[1] + s[2] >= 1 and s[0] >= t_w]
        if inc:
            d_start = inc[0][0] - t_w
            d_end = inc[-1][0] - t_w
        else:
            d_start, d_end = 2.0, rec["warmup"]["wall_s"]
    else:
        # official: decode assumed to start after ~10% of wall, span = remaining 90%
        d_start = round(rec["warmup"]["wall_s"] * 0.10, 3)
        d_end = rec["warmup"]["wall_s"]
    rec["warmup_decode_start_offset_s"] = round(d_start, 3)
    rec["warmup_decode_span_s"] = round(d_end - d_start, 3)
    mark(f"DECODE_PHASE warmup start_offset={d_start:.2f}s span={d_end - d_start:.2f}s")

    # ---- schedule gen2 so the capture trigger hits ~frame 30 ----
    frames = rec["warmup"]["frames"] or REF["frames"]
    delay_to_frame30 = d_start + (TARGET_FRAME / frames) * (d_end - d_start)
    gen2_start = T_ARM + 1.0 - delay_to_frame30
    rec["gen2_start_scheduled_unix"] = round(gen2_start, 3)
    rec["delay_to_frame30_s"] = round(delay_to_frame30, 3)
    mark(f"SCHEDULE gen2 at t+{gen2_start - time.time():.1f}s "
         f"(frame30 ≈ T_arm+1.0, busy-wait {gen2_start - time.time():.1f}s)")
    samples.clear()
    while time.time() < gen2_start:
        time.sleep(0.2)
    rec["gen2_start_actual_unix"] = round(time.time(), 3)
    mark("GEN2_START (profiled generation)")

    rec["profiled"] = gen_record("profiled")
    stop.set()
    time.sleep(0.05)
    rec["poller_n"] = len(samples)
    # keep poller data compact: only around gen2 (drop warmup half)
    rec["poller_samples_gen2"] = [s for s in samples if s[0] >= rec["gen2_start_actual_unix"] - 0.5]

    rec["bit_exact"] = bool(rec["profiled"]["codes_match_ref"] and rec["profiled"]["pcm_match_ref"]
                            and rec["profiled"]["frames"] == REF["frames"]
                            and rec["profiled"]["sr"] == REF["sr"])
    rec["done_unix"] = round(time.time(), 3)
    with open(OUT_JSON, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, ensure_ascii=False, default=str)
    mark(f"DONE bit_exact={rec['bit_exact']} -> {OUT_JSON}")
    time.sleep(SETTLE_S)
    hard_exit(0)


if __name__ == "__main__":
    main()
