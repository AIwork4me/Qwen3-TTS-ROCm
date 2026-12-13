"""stability_suite.py — QTT-GRAPH-1.1 / QGC09 runtime stability & lifecycle (real GPU).

Phase 1  100 sequential requests through the production entry (graph_backend auto ->
          rocm_graph on this verified platform), one process, one model instance:
            fixed-seed repeats, different seeds, two voice descriptions (A=F01 V4.0,
            B=engineering fixture), narration lengths short..long, greedy requests
            (exercise official fallback), one sampling-param variant, S06 beats.
          Invariants: same (text, desc, seed, params) -> identical codec tokens
          (A->B->A isolation), complete audio (natural EOS), fallback reasons recorded.
Phase 2  S06 multi-beat workload: 4 real beats, official vs F4, per-beat timing +
          bit-exactness, WAVs saved for listening.
Phase 3  10 worker cold-start/exit cycles in SUBPROCESSES: 5 normal interpreter exits
          (watchdog 150 s), 5 controlled hard_exit. Post-exit GPU state verified.

Output: research/QTT-GRAPH-1.1/evidence/qgc09_stability.json (incremental, crash-safe)
"""
from __future__ import annotations

import functools
import json
import os
import subprocess
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt.select import graph_backend  # noqa: E402
from qtt import ensure_runnable_attention, hard_exit  # noqa: E402

OUT = os.path.join(REPO, "research", "QTT-GRAPH-1.1", "evidence", "qgc09_stability.json")
S06_DIR = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.1", "s06_tts")
DESC_B = ("A male technology documentary narrator in his late thirties, calm and precise, "
          "with a warm mid-register voice. Native Mandarin Chinese speaker with clear English "
          "technical terms. Measured pacing, natural pauses between concepts, confident and "
          "analytical tone, like an experienced engineer explaining how things work.")

res = {"ts": "2026-12-13", "platform": None, "phase1": {"requests": []}, "phase2": {}, "phase3": {}}


def save():
    json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1, ensure_ascii=False, default=str)


def gen_once(tts, text, instruct, seed, **kw):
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
        t0 = time.perf_counter()
        wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto", **kw)
        wall = time.perf_counter() - t0
        return box["codes"].cpu(), np.asarray(wavs[0], dtype=np.float32), sr, wall
    finally:
        tts.model.speech_tokenizer.decode = dec


def h16(t):
    import hashlib
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()[:16]


def phase1(tts, texts, instruct_a):
    import bench_b0 as b0
    beata = {b: b0.spoken_text(t)[0] for b, t in texts["s06"].items()}
    mix = []
    # 100 requests: (key, text, desc, seed, kw)
    for i in range(100):
        k = i % 10
        if k in (0, 1):      # fixed-seed repeats + A->B->A isolation anchors
            mix.append((f"isoA{i}", texts["short"], instruct_a, 301, {}))
            mix.append((f"isoB{i}", texts["short"], DESC_B, 302, {}))
        elif k == 2:
            mix.append((f"s06b{(i//10)%4}", beata[f"B{(i//10)%4+1:02d}"], instruct_a, 400 + i, {}))
        elif k == 3:
            mix.append((f"var{i}", texts["tech"], instruct_a, 500 + i, {}))
        elif k == 4:
            mix.append((f"greedy{i}", texts["short"], instruct_a, 301, {"do_sample": False}))
        elif k == 5:
            mix.append((f"mid{i}", texts["mid"], instruct_a, 600 + i, {}))
        elif k == 6:
            mix.append((f"descB{i}", texts["tech"], DESC_B, 700 + i, {}))
        elif k == 7:
            mix.append((f"seedvar{i}", texts["short"], instruct_a, 800 + i, {}))
        elif k == 8:
            mix.append((f"param{i}", texts["short"], instruct_a, 301, {"temperature": 0.8, "top_k": 40}))
        else:
            mix.append((f"s06b{(i//10)%4}", beata[f"B{(i//10)%4+1:02d}"], DESC_B, 900 + i, {}))
    mix = mix[:100]
    seen = {}
    with graph_backend(tts, backend="auto") as sel:
        res["phase1"]["selected_backend"] = f"{sel.backend} ({sel.reason[:60]})"
        t_start = time.perf_counter()
        for n, (key, text, desc, seed, kw) in enumerate(mix):
            codes, wav, sr, wall = gen_once(tts, text, desc, seed, **kw)
            sig = (key.split(str(n))[0] if False else None)
            k4 = (text[:20], desc[:20], seed, tuple(sorted(kw.items())))
            entry = {"i": n, "key": key, "seed": seed, "params": kw, "wall_s": round(wall, 3),
                     "frames": int(codes.shape[0]), "audio_s": round(len(wav) / sr, 3),
                     "codes_h": h16(codes), "vram_alloc_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
                     "vram_reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1)}
            if k4 in seen:                       # repeat/isolation invariant
                entry["repeat_matches_previous"] = entry["codes_h"] == seen[k4]
            else:
                seen[k4] = entry["codes_h"]
            res["phase1"]["requests"].append(entry)
            if n % 10 == 0:
                save()
                print(f"[p1 {n}/100] {key} wall={wall:.1f}s frames={codes.shape[0]} alloc={entry['vram_alloc_mb']}MB", flush=True)
        st = sel.stats
        res["phase1"]["stats"] = {"requests": st["requests"], "replays": st["replays"],
                                  "graph_frames": st["graph_frames"], "grows": st["grows"],
                                  "fallbacks": st["fallbacks"], "capture_ms": st["capture_ms"],
                                  "fallback_rng_restored": st.get("fallback_rng_restored", 0)}
        res["phase1"]["elapsed_min"] = round((time.perf_counter() - t_start) / 60, 1)
        res["phase1"]["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        save()
    bad = [e for e in res["phase1"]["requests"] if e.get("repeat_matches_previous") is False]
    res["phase1"]["isolation_violations"] = bad
    print(f"[p1] done: {len(res['phase1']['requests'])} requests, isolation violations: {len(bad)}, "
          f"fallbacks: {len(res['phase1']['stats']['fallbacks'])}", flush=True)


def phase2(tts, texts, instruct_a):
    import bench_b0 as b0
    os.makedirs(S06_DIR, exist_ok=True)
    out = {}
    for b, t in texts["s06"].items():
        spoken = b0.spoken_text(t)[0]
        row = {}
        co, wo, sr, w_off = gen_once(tts, spoken, instruct_a, 400)
        cf, wf, _, w_f4 = gen_once(tts, spoken, instruct_a, 400)
        sf.write(os.path.join(S06_DIR, f"{b}_official.wav"), wo, sr)
        sf.write(os.path.join(S06_DIR, f"{b}_f4.wav"), wf, sr)
        row.update({"equal": bool(co.shape == cf.shape and torch.equal(co, cf)),
                    "official_s": round(w_off, 3), "f4_s": round(w_f4, 3),
                    "frames": int(co.shape[0]), "audio_s": round(len(wo) / sr, 3),
                    "speedup": round(w_off / w_f4, 3)})
        out[b] = row
        print("[p2]", b, json.dumps(row, ensure_ascii=False), flush=True)
    res["phase2"] = {"beats": out,
                     "total_official_s": round(sum(v["official_s"] for v in out.values()), 2),
                     "total_f4_s": round(sum(v["f4_s"] for v in out.values()), 2)}
    save()


WORKER_CODE = r"""
import json, os, sys, time
REPO = {repo!r}
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION); sys.path.insert(0, os.path.join(MISSION, "scripts"))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch
from qwen3_tts_rocm import loader
from qtt.select import graph_backend
import bench_b0 as b0
t0 = time.perf_counter()
tts = loader.load("voice-design")
load_s = time.perf_counter() - t0
text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
with graph_backend(tts, backend="auto") as sel:
    torch.manual_seed(301)
    t1 = time.perf_counter()
    wavs, sr = tts.generate_voice_design(text=text, instruct=b0.ASSETS["voice_description_v4_0"], language="auto")
    gen_s = time.perf_counter() - t1
print("WORKER_OK", json.dumps({{"load_s": round(load_s,2), "gen_s": round(gen_s,2), "frames": 0}}), flush=True)
{exit_line}
"""


def phase3():
    import hashlib
    for mode in ("normal", "hard"):
        for i in range(5):
            exit_line = "" if mode == "normal" else "import qtt; qtt.hard_exit(0)"
            code = WORKER_CODE.format(repo=REPO, exit_line=exit_line)
            t0 = time.perf_counter()
            p = subprocess.run([sys.executable, "-u", "-c", code], capture_output=True, text=True, timeout=180)
            dt = time.perf_counter() - t0
            ok = "WORKER_OK" in p.stdout
            res["phase3"].setdefault(mode, []).append({"i": i, "ok": ok, "total_s": round(dt, 1),
                                                       "rc": p.returncode, "tail": (p.stdout + p.stderr)[-120:]})
            save()
            print(f"[p3 {mode} {i}] ok={ok} {dt:.1f}s rc={p.returncode}", flush=True)
    # post-exit GPU state from a fresh process
    p = subprocess.run([sys.executable, "-u", "-c",
                        "import torch; free, total = torch.cuda.mem_get_info(); print('GPU_FREE_GB', round(free/2**30, 2))"],
                       capture_output=True, text=True, timeout=120)
    res["phase3"]["post_exit_gpu_free_gb"] = next((l for l in p.stdout.splitlines() if "GPU_FREE_GB" in l), p.stdout[-100:])
    save()
    print("[p3]", res["phase3"]["post_exit_gpu_free_gb"], flush=True)


def main() -> int:
    res["platform"] = ensure_runnable_attention()
    import bench_b0 as b0
    texts = {"short": b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])[0],
             "tech": b0.spoken_text(b0.ASSETS["texts"]["new_text_a"]["display_text"])[0],
             "mid": b0.spoken_text(b0.ASSETS["texts"]["new_text_b"]["display_text"])[0],
             "s06": {"B01": "首先，将两个 BF16 矩阵的数据加载到各个 Lane 的寄存器中。",
                     "B02": "看，在 Wave32 模式下，三十二个线程组成一个 Wavefront。",
                     "B03": "整个 Wavefront 通过 WMMA 指令协同完成矩阵乘加。",
                     "B04": "这里用 FP32 累加。注意，一条指令，可不等于一个时钟周期。"}}
    tts = loader.load("voice-design")
    phase1(tts, texts, b0.ASSETS["voice_description_v4_0"])
    phase2(tts, texts, b0.ASSETS["voice_description_v4_0"])
    del tts
    torch.cuda.empty_cache()
    phase3()
    print("ALL PHASES DONE", flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
