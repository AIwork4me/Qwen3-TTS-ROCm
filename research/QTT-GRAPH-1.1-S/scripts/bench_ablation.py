"""bench_ablation.py — QTT-GRAPH-1.1-S / QTS01 ablation matrix (F0/F1/F2/F3/F4/F5 vs B1).

F1 = NEW no-graph control (backend "static_eager"): the exact F4 computation path — same
StaticCache, same device-built 4D additive mask, same modules, same op call order, predictor
per frame through `run_eager` (fresh DynamicCache = official nested-generate semantics) —
with NO graph capture or replay. It isolates what StaticCache+mask alone contribute, so the
F4-F1 gap measures the pure HIP-graph capture/replay benefit on the identical computation.

Matrix (one cold process per model):
  voice-design : B1 + F0 + F1 + F2 + F3 + F4 + F5  x  {vd_short seeds 101,102; vd_tech 102,103}
  base         : B1 + F1 + F4                       x  {base_short 201,202; base_tech 202,203}
Interleaved rep -> scenario -> backend (same convention as bench_h2h); 48-frame warmup per
backend first (captures land in warmup; F1 warms the allocator). Every record is checked
bit-exact (codes + PCM sha256) against the B1 record of the same (scenario, seed).

Output: research/QTT-GRAPH-1.1-S/evidence/qts01_ablation_{model}.json (+ .log)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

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

OUT_DIR = os.path.join(REPO, "research", "QTT-GRAPH-1.1-S", "evidence")
ABLATION_BACKENDS = {"voice-design": ["official", "lean_eager", "static_eager", "pred_graph",
                                      "talker_graph", "full_graph", "hybrid"],
                     "base": ["official", "static_eager", "full_graph"]}
ABL_SEEDS = {"vd_short": (101, 102), "vd_tech": (102, 103), "base_short": (201, 202), "base_tech": (202, 203)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["voice-design", "base"], required=True)
    a = ap.parse_args()
    model = a.model
    scens = ["vd_short", "vd_tech"] if model == "voice-design" else ["base_short", "base_tech"]
    backends = ABLATION_BACKENDS[model]
    out = {"schema": "qtt-graph-1.1-S/ablation/1.0", "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "model": model, "platform": ensure_runnable_attention(), "torch": torch.__version__,
           "hip": torch.version.hip, "gpu": torch.cuda.get_device_name(0),
           "backends": backends, "scenarios": scens, "seeds": {s: list(ABL_SEEDS[s]) for s in scens},
           "warmup": [], "records": [], "bit_exact": {}, "summary": {}}
    out_path = os.path.join(OUT_DIR, f"qts01_ablation_{model}.json")

    def save():
        json.dump(out, open(out_path, "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    t0 = time.perf_counter()
    tts = loader.load(model)
    out["load_s"] = round(time.perf_counter() - t0, 2)
    TEXTS = {s: b0.spoken_text(b0.ASSETS["texts"][h2h.SCEN[s][1]]["display_text"]) for s in scens}
    PROMPT = None
    if model == "base":
        t0 = time.perf_counter()
        PROMPT = tts.create_voice_clone_prompt(ref_audio=b0.REF_WAV,
                                               ref_text=open(b0.REF_TEXT_FILE, encoding="utf-8").read())
        out["icl_ref_encode_s"] = round(time.perf_counter() - t0, 3)
    rts = {b: GraphRuntime(tts, b) for b in backends if b != "official"}

    def gen(backend, scen, seed, **kw):
        kind = h2h.SCEN[scen][3]
        return h2h.run_one(tts, kind, TEXTS[scen][0], seed, backend, rt=rts.get(backend),
                           instruct=b0.ASSETS["voice_description_v4_0"] if kind == "vd" else None,
                           prompt_items=PROMPT if kind == "base" else None, **kw)

    # ---- warmup per backend (48 frames, seed 777) ---- #
    for b in backends:
        rec, *_ = gen(b, scens[0], 777, max_new_tokens=48)
        rec.update({"scenario": scens[0], "role": "warmup"})
        out["warmup"].append(rec)
        print(f"[abl] warmup {b}: wall={rec['wall_s']}s captured={rec['runtime'] and rec['runtime']['captured_this_run_ms']}",
              flush=True)
    save()

    # ---- interleaved formal records: seed -> scenario -> backend ---- #
    for rep in range(2):                                     # 2 seeds per scenario
        for scen in scens:
            seed = ABL_SEEDS[scen][rep]
            for b in backends:
                rec, wav, sr, codes = gen(b, scen, seed)
                rec.update({"scenario": scen, "rep": rep, "seed": seed, "text_key": h2h.SCEN[scen][1]})
                out["records"].append(rec)
                save()
                rt_info = rec["runtime"] or {}
                print(f"[abl] {scen} {b} seed{seed}: wall={rec['wall_s']}s audio={rec['audio_s']}s "
                      f"ms/frame={rec['ms_per_frame']} replays={rt_info.get('replays')} "
                      f"eager_frames={rt_info.get('eager_frames')} grows={rt_info.get('grows')} "
                      f"fb={rt_info.get('fallbacks')}", flush=True)

    # ---- bit-exactness vs B1 same (scenario, seed) ---- #
    b1 = {(r["scenario"], r["seed"]): r for r in out["records"] if r["backend"] == "official"}
    for r in out["records"]:
        base = b1.get((r["scenario"], r["seed"]))
        if base is None:
            continue
        key = f"{r['scenario']}/{r['backend']}/seed{r['seed']}"
        out["bit_exact"][key] = {
            "codes": r["codes_sha256"] == base["codes_sha256"],
            "pcm": r["pcm_sha256"] == base["pcm_sha256"],
            "frames": r["frames"] == base["frames"], "sr": r["sr"] == base["sr"],
            "complete": r["complete"] == base["complete"]}
    bad = [k for k, v in out["bit_exact"].items() if not all(v.values())]
    out["bit_exact_verdict"] = {"all_exact": not bad, "non_exact": bad}

    # ---- summary: median wall + ms/frame per (scenario, backend) ---- #
    import numpy as np
    for scen in scens:
        for b in backends:
            rs = [r for r in out["records"] if r["scenario"] == scen and r["backend"] == b]
            if not rs:
                continue
            out["summary"][f"{scen}/{b}"] = {
                "n": len(rs), "wall_s_median": round(float(np.median([x["wall_s"] for x in rs])), 3),
                "ms_per_frame_median": round(float(np.median([x["ms_per_frame"] for x in rs])), 2),
                "speedup_vs_B1_same_seed_median": round(float(np.median(
                    [b1[(scen, x["seed"])]["wall_s"] / x["wall_s"] for x in rs])), 3)}
    out["done"] = True
    out["elapsed_min"] = round((time.perf_counter() - t0) / 60, 1)
    save()
    print(json.dumps(out["bit_exact_verdict"], indent=1), flush=True)
    print(json.dumps(out["summary"], indent=1, ensure_ascii=False), flush=True)
    print("written", out_path, flush=True)
    return 0


if __name__ == "__main__":
    hard_exit(main())
