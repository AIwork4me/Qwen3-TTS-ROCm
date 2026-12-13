#!/usr/bin/env python
"""bench_b0.py — QTT-GRAPH-1.0 / QG00: B0 official BF16 baseline benchmark.

Official path ONLY: qwen3-tts-rocm loader (bf16 + sdpa on HIP) into official
qwen-tts 0.1.1 generate_voice_design / create_voice_clone_prompt +
generate_voice_clone with checkpoint-default sampling (natural EOS,
max_new_tokens left at the checkpoint default 8192). No graphs, no static
cache, no custom sampling — untouched official semantics.

Scenarios (F01 assets, dictionary-converted spoken text; seeds frozen):
  vd_short    casting text    VD   seed 101 — rep 0 doubles as the
              ENGINEERING_TEST_ONLY reference voice for Base ICL
  vd_mid      new_text_a      VD   seed 102
  vd_long     new_text_c      VD   seed 103
  base_short  new_text_a      Base seed 201 (ICL ref = vd_short output)
  base_mid    new_text_b      Base seed 202
  base_long   new_text_c      Base seed 203

Timing instrumentation is OBSERVER-ONLY (wraps talker.forward /
talker.model.forward / code_predictor.generate with wall timers; call order
and semantics untouched). Formal wall clock is measured around the official
call itself; component timers are attribution diagnostics.

Usage:
  .venv/Scripts/python.exe bench_b0.py --reps 1            # validation pass
  .venv/Scripts/python.exe bench_b0.py --reps 3            # formal pass
  .venv/Scripts/python.exe bench_b0.py --scenarios vd_short
"""
from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
import re
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")

import numpy as np
import soundfile as sf
import torch

from qwen3_tts_rocm import loader, models as rocm_models

ASSET_PATH = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "configs", "f01_assets.json")
WAV_ROOT = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.0")
REF_DIR = os.path.join(WAV_ROOT, "reference")   # ONE reference for every candidate
WAV_DIR = os.path.join(WAV_ROOT, "baseline")    # overridden per --attn in main()
OUT_DEFAULT = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "benchmark", "b0_benchmark.json")
REF_WAV = os.path.join(REF_DIR, "ref_engineering_test_only.wav")
REF_TEXT_FILE = os.path.join(REF_DIR, "ref_engineering_test_only.ref_text.txt")
REF_MANIFEST = os.path.join(REF_DIR, "ref_engineering_test_only.manifest.json")
REF_ATTN = "eager"   # attention config that produced the reference (B0 default sdpa FAILS on this stack)

SEEDS = {"vd_short": 101, "vd_mid": 102, "vd_long": 103,
         "base_short": 201, "base_mid": 202, "base_long": 203}
TEXT_FOR = {"vd_short": "casting_short_vd", "vd_mid": "new_text_a", "vd_long": "new_text_c_full_regression",
            "base_short": "new_text_a", "base_mid": "new_text_b", "base_long": "new_text_c_full_regression"}

# --------------------------------------------------------------------------- #
# F01 dictionary conversion (V1.8.0, minimal correction, single pass,
# case-sensitive, ASCII identifier boundaries, Chinese adjacency allowed)
# --------------------------------------------------------------------------- #
ASSETS = json.load(open(ASSET_PATH, encoding="utf-8"))
DICT_REPL = ASSETS["pronunciation_dictionary_v1_8_0"]["replacements"]
_PROSODY = ASSETS["pronunciation_dictionary_v1_8_0"]["verified_prosody_rules"]
_ORDER = sorted(DICT_REPL, key=len, reverse=True)
_BOUND = r"(?<![A-Za-z0-9_.+-]){}(?![A-Za-z0-9_.+-])"
_COMBINED = re.compile(_BOUND.format("(?:" + "|".join(re.escape(t) for t in _ORDER) + ")"))
_PROSODY_RE = [(re.compile(_BOUND.format(re.escape(k))), v) for k, v in _PROSODY.items()]


def spoken_text(display: str) -> tuple[str, list[str]]:
    hits = [m.group(0) for m in _COMBINED.finditer(display)]
    s = _COMBINED.sub(lambda m: DICT_REPL[m.group(0)], display)
    for rx, rep in _PROSODY_RE:
        s = rx.sub(rep, s)
    return s, hits


# --------------------------------------------------------------------------- #
# Observer-only instrumentation
# --------------------------------------------------------------------------- #
class Timers:
    """Observer-only wall timers. NOTE: HF generate() validates model kwargs via
    inspect.signature(self.forward), so every wrapper MUST keep the original
    signature (functools.wraps) — a bare (*a, **k) wrapper breaks the official
    path ("model_kwargs are not used by the model")."""

    def __init__(self):
        self.stats: dict[str, list[float, int]] = {}
        self.last_codes = None  # codec tensor handed to speech_tokenizer.decode

    def reset(self):
        self.stats = {}
        self.last_codes = None

    def wrap(self, obj, name, key, on_call=None):
        orig = getattr(obj, name)

        @functools.wraps(orig)
        def timed(*a, **k):
            t0 = time.perf_counter()
            r = orig(*a, **k)
            dt = (time.perf_counter() - t0) * 1000.0
            tot, n = self.stats.get(key, (0.0, 0))
            self.stats[key] = (tot + dt, n + 1)
            if on_call is not None:
                on_call(a, k, dt)
            return r

        setattr(obj, name, timed)
        return timed

    def install(self, tts):
        talker = tts.model.talker
        self.wrap(talker, "forward", "talker_fwd_ms")
        self.wrap(talker.model, "forward", "talker_model_ms")
        self.wrap(talker.code_predictor, "generate", "pred_ms")
        self.wrap(tts.model.speech_tokenizer, "decode", "codec_decode_ms",
                  on_call=lambda a, k, dt: self._stash_codes(a, k))

    def _stash_codes(self, a, k):
        items = a[0] if a else k.get("x")
        if items:
            self.last_codes = items[0]["audio_codes"].detach().clone()

    def ms(self, key):
        return round(self.stats.get(key, (0.0, 0))[0], 1)

    def calls(self, key):
        return self.stats.get(key, (0.0, 0))[1]


TIMERS = Timers()


def sha256_file(path, chunk=1 << 22):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def save_wav(path, wav, sr):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.asarray(wav, dtype=np.float32), sr)


def peak_vram():
    return {
        "alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.max_memory_reserved() / 2**20, 1),
    }


def run_generation(tts, kind, text, seed, instruct=None, prompt_items=None):
    TIMERS.reset()
    torch.manual_seed(seed)
    t0 = time.perf_counter()
    if kind == "vd":
        wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language="auto")
    else:
        wavs, sr = tts.generate_voice_clone(text=text, language="auto", voice_clone_prompt=prompt_items)
    wall_s = time.perf_counter() - t0
    wav = np.asarray(wavs[0], dtype=np.float32)
    audio_s = len(wav) / sr
    # exact codec frame count from the tensor the official path decodes;
    # without instrumentation fall back to the 12.5 Hz frame rate (1920 samples/frame @ 24 kHz)
    frames = (int(TIMERS.last_codes.shape[0]) if TIMERS.last_codes is not None
              else int(len(wav) * 12.5 // sr))
    rec = {
        "wall_s": round(wall_s, 3),
        "audio_s": round(audio_s, 3),
        "frames": frames,
        "sr": sr,
        "rtf": round(wall_s / audio_s, 4) if audio_s > 0 else None,       # lower = faster
        "realtime_speed": round(audio_s / wall_s, 4) if wall_s > 0 else None,  # >1 = faster than realtime
        "frames_per_s": round(frames / wall_s, 2) if wall_s > 0 else None,
        "ms_per_frame": round(wall_s * 1000 / frames, 2) if frames else None,
        "timers": {
            "talker_fwd_ms": TIMERS.ms("talker_fwd_ms"),
            "talker_model_ms": TIMERS.ms("talker_model_ms"),
            "pred_generate_ms": TIMERS.ms("pred_ms"),
            "pred_calls": TIMERS.calls("pred_ms"),
            "talker_fwd_calls": TIMERS.calls("talker_fwd_ms"),
        },
        "vram": peak_vram(),
    }
    if TIMERS.last_codes is not None:
        c = TIMERS.last_codes
        rec["codes_shape"] = list(c.shape)
        rec["samples_per_frame"] = round(len(wav) / c.shape[0], 2)
        rec["codec_eos_in_output"] = int((c[:, 0] == 2150).sum())
    return rec, wav, sr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", default="vd_short,vd_mid,vd_long,base_short,base_mid,base_long")
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--out", default=OUT_DEFAULT)
    ap.add_argument("--reuse-ref", action="store_true",
                    help="reuse existing ENGINEERING_TEST_ONLY reference instead of regenerating")
    ap.add_argument("--attn", default="default", choices=["default", "sdpa_math", "eager"],
                    help="default = loader sdpa (FAILS on this stack); sdpa_math = sdpa impl + "
                         "MATH backend only; eager = transformers eager attention")
    ap.add_argument("--no-timers", action="store_true",
                    help="formal timing: no instrumentation wrappers at all (official path untouched)")
    a = ap.parse_args()
    scenarios = [s.strip() for s in a.scenarios.split(",") if s.strip()]
    global WAV_DIR
    WAV_DIR = os.path.join(WAV_ROOT, "baseline_" + a.attn)
    os.makedirs(WAV_DIR, exist_ok=True)
    os.makedirs(REF_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    load_kw = {}
    if a.attn == "eager":
        load_kw["attn_implementation"] = "eager"
    elif a.attn == "sdpa_math":       # official PyTorch switches: fused backends off -> MATH only
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        assert not torch.backends.cuda.flash_sdp_enabled() and not torch.backends.cuda.mem_efficient_sdp_enabled()

    out = {"conventions": {"rtf": "wall_s / audio_s", "realtime_speed": "audio_s / wall_s"},
           "run_ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "reps": a.reps,
           "instrumented": not a.no_timers, "attn": a.attn, "records": []}

    vd_needed = [s for s in scenarios if s.startswith("vd_")]
    base_needed = [s for s in scenarios if s.startswith("base_")]

    # ---------------- VoiceDesign phase ----------------
    ref_ok = a.reuse_ref and os.path.exists(REF_WAV)
    if vd_needed or not ref_ok:
        t0 = time.perf_counter()
        vd = loader.load("voice-design", **load_kw)
        out["vd_load_s"] = round(time.perf_counter() - t0, 2)
        out["vd_model_dir"] = str(rocm_models.local_dir("voice-design"))
        if not a.no_timers:
            TIMERS.install(vd)
        torch.cuda.reset_peak_memory_stats()

        if not ref_ok and any(s.startswith("base_") for s in scenarios) and a.attn == REF_ATTN:
            # generate the ENGINEERING_TEST_ONLY reference now via vd_short
            text, hits = spoken_text(ASSETS["texts"]["casting_short_vd"]["display_text"])
            rec, wav, sr = run_generation(vd, "vd", text, SEEDS["vd_short"], instruct=ASSETS["voice_description_v4_0"])
            save_wav(REF_WAV, wav, sr)
            open(REF_TEXT_FILE, "w", encoding="utf-8").write(text)
            json.dump({"marker": "ENGINEERING_TEST_ONLY",
                       "note": "officially generated via VoiceDesign (F01 V4.0) reading the converted casting text; NOT a user-approved F01 asset",
                       "seed": SEEDS["vd_short"], "sr": sr, "sha256": sha256_file(REF_WAV),
                       "dict_hits": hits, "record": rec},
                      open(REF_MANIFEST, "w", encoding="utf-8"), indent=2)
            rec.update({"scenario": "vd_short_refgen", "seed": SEEDS["vd_short"], "rep": 0,
                        "text_kind": "casting_short_vd(spoken)", "dict_hits": hits})
            out["records"].append(rec)
            ref_ok = True

        for scen in vd_needed:
            text, hits = spoken_text(ASSETS["texts"][TEXT_FOR[scen]]["display_text"])
            for rep in range(a.reps):
                rec, wav, sr = run_generation(vd, "vd", text, SEEDS[scen], instruct=ASSETS["voice_description_v4_0"])
                save_wav(os.path.join(WAV_DIR, f"{scen}_rep{rep}.wav"), wav, sr)
                rec.update({"scenario": scen, "seed": SEEDS[scen], "rep": rep,
                            "text_kind": TEXT_FOR[scen] + "(spoken)", "dict_hits": hits})
                out["records"].append(rec)
                print(f"[b0] {scen} rep{rep}: wall={rec['wall_s']}s audio={rec['audio_s']}s "
                      f"RTF={rec['rtf']} speed={rec['realtime_speed']}x frames={rec['frames']}", flush=True)
        loader.unload(vd)

    # ---------------- Base ICL phase ----------------
    if base_needed:
        t0 = time.perf_counter()
        base = loader.load("base", **load_kw)
        out["attn_impl"] = {"talker": str(base.model.talker.config._attn_implementation),
                            "talker_model": str(base.model.talker.model.config._attn_implementation),
                            "predictor": str(base.model.talker.code_predictor.config._attn_implementation)}
        out.setdefault("base_load_s", round(time.perf_counter() - t0, 2))
        out["base_model_dir"] = str(rocm_models.local_dir("base"))
        if not a.no_timers:
            TIMERS.install(base)
        torch.cuda.reset_peak_memory_stats()

        # reference prompt (official ICL path; ref encode timed)
        t0 = time.perf_counter()
        prompt_items = base.create_voice_clone_prompt(ref_audio=REF_WAV, ref_text=open(REF_TEXT_FILE, encoding="utf-8").read())
        out["ref_encode_s"] = round(time.perf_counter() - t0, 3)

        for scen in base_needed:
            text, hits = spoken_text(ASSETS["texts"][TEXT_FOR[scen]]["display_text"])
            for rep in range(a.reps):
                rec, wav, sr = run_generation(base, "base", text, SEEDS[scen], prompt_items=prompt_items)
                save_wav(os.path.join(WAV_DIR, f"{scen}_rep{rep}.wav"), wav, sr)
                rec.update({"scenario": scen, "seed": SEEDS[scen], "rep": rep,
                            "text_kind": TEXT_FOR[scen] + "(spoken)", "dict_hits": hits,
                            "ref": {"marker": "ENGINEERING_TEST_ONLY", "sha256": sha256_file(REF_WAV)}})
                out["records"].append(rec)
                print(f"[b0] {scen} rep{rep}: wall={rec['wall_s']}s audio={rec['audio_s']}s "
                      f"RTF={rec['rtf']} speed={rec['realtime_speed']}x frames={rec['frames']}", flush=True)
        loader.unload(base)

    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"[b0] written {a.out} ({len(out['records'])} records)")
    return 0


if __name__ == "__main__":
    sys.exit(main())