"""objective_eval.py — QTT-GRAPH-1.1 / QGC05 objective quality evaluation (isolated CPU env).

Evaluators (all recorded in EVALUATOR_SPEC.md / EVALUATOR_MANIFEST.json):
  * ASR / CER: FunASR Paraformer-zh large (16k) + fsmn-vad, from ModelScope.
  * CER computation: jiwer (char-level on normalized text).
  * Speaker similarity: Resemblyzer GE2E LSTM encoder, cosine.
  * Acoustic: soundfile/numpy (duration, clipping, silence); librosa pyin F0 if available.

Reference text = SPOKEN text (dictionary V1.8.0 applied, single pass) — never display_text:
the ASR hears the spoken form ("Rock 'em"), so comparing against display_text would
misjudge correct pronunciations as errors (QGC05 key requirement).

Frozen thresholds (declared BEFORE any measurement; do not loosen after seeing results):
  Tier B research acceptance (NOT production admission):
    delta_CER(candidate, official)     <= 0.02
    speaker_similarity(A, B)           >= 0.95
    duration_ratio(A/B)                in [0.9, 1.1]
    clipping_increase                  <= 0.001
    silence_ratio_diff                 <= 0.05
  Voice-quality reference (informational, not pass/fail): official-path CER itself.

Usage (repo root):
  set MODELSCOPE_CACHE=research/QTT-GRAPH-1.1/eval_models
  research/QTT-GRAPH-1.1/.eval-venv/Scripts/python.exe research/QTT-GRAPH-1.1/scripts_eval/objective_eval.py
"""
from __future__ import annotations

import json
import os
import re
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
R11 = os.path.join(REPO, "research", "QTT-GRAPH-1.1")
REPORTS = os.path.join(REPO, "reports", "QTT-GRAPH-1.1")
ASSETS = json.load(open(os.path.join(REPO, "research", "QTT-GRAPH-1.0", "configs", "f01_assets.json"),
                        encoding="utf-8"))

THRESHOLDS = {  # frozen before measurement
    "delta_CER_max": 0.02, "speaker_sim_min": 0.95, "duration_ratio": [0.9, 1.1],
    "clipping_increase_max": 0.001, "silence_ratio_diff_max": 0.05,
}

# ---- spoken-text conversion (mirror of bench_b0, pure python, same semantics) ---- #
DICT_REPL = ASSETS["pronunciation_dictionary_v1_8_0"]["replacements"]
_PROSODY = ASSETS["pronunciation_dictionary_v1_8_0"].get("verified_prosody_rules", {})
_ORDER = sorted(DICT_REPL, key=len, reverse=True)
_BOUND = r"(?<![A-Za-z0-9_.+-]){}(?![A-Za-z0-9_.+-])"
_COMBINED = re.compile(_BOUND.format("(?:" + "|".join(re.escape(t) for t in _ORDER) + ")"))
_PROSODY_RE = [(re.compile(_BOUND.format(re.escape(k))), v) for k, v in _PROSODY.items()]


def spoken_text(display: str) -> str:
    s = _COMBINED.sub(lambda m: DICT_REPL[m.group(0)], display)
    for rx, rep in _PROSODY_RE:
        s = rx.sub(rep, s)
    return s


TEXTS = {k: spoken_text(v["display_text"]) for k, v in ASSETS["texts"].items()}
SCEN_TEXT = {"vd_short": "casting_short_vd", "vd_tech": "new_text_a",
             "vd_long": "new_text_c_full_regression", "base_short": "new_text_a", "base_tech": "new_text_b"}

# evaluation set: the 2 non-exact Tier B pairs + Tier S voice-quality baselines + A/B spot checks
EVAL_SET = [
    # (wav rel path, scenario, backend, seed)
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/long/vd_long_official_rep0_seed104.wav", "vd_long", "B1", 104),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/long/vd_long_full_graph_rep0_seed104.wav", "vd_long", "F4", 104),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/long/vd_long_hybrid_rep0_seed104.wav", "vd_long", "F5", 104),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/p0/vd_short_official_rep0_seed101.wav", "vd_short", "B1", 101),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/p0/vd_short_full_graph_rep0_seed101.wav", "vd_short", "F4", 101),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/p0/vd_tech_official_rep0_seed102.wav", "vd_tech", "B1", 102),
    ("artifacts/QTT-GRAPH-1.0/h2h/voice-design/sdpa_math/p0/vd_tech_full_graph_rep0_seed102.wav", "vd_tech", "F4", 102),
    ("artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_official_rep0_seed201.wav", "base_short", "B1", 201),
    ("artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_short_full_graph_rep0_seed201.wav", "base_short", "F4", 201),
    ("artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_tech_official_rep0_seed202.wav", "base_tech", "B1", 202),
    ("artifacts/QTT-GRAPH-1.0/h2h/base/sdpa_math/p0/base_tech_full_graph_rep0_seed202.wav", "base_tech", "F4", 202),
]

_FWIDTH = str.maketrans("０１２３４５６７８９ａｂｃｄｅｆｇｈｉｊｋｌｍｎｏｐｑｒｓｔｕｖｗｘｙｚＡＢＣＤＥＦＧＨＩＪＫＬＭＮＯＰＱＲＳＴＵＶＷＸＹＺ",
                        "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


def normalize(t: str) -> str:
    """ASR-vs-reference normalization: strip whitespace/punct, lowercase, full->half width."""
    t = t.translate(_FWIDTH).lower()
    return re.sub(r"[\s\p{P}，。！？、；：「」『』（）《》…—·,.!?;:'\"()\[\]-]+", "", t)


def normalize_simple(t: str) -> str:
    t = t.translate(_FWIDTH).lower()
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]", "", t)


def main() -> int:
    import numpy as np
    import soundfile as sf
    from jiwer import cer as jiwer_cer
    from funasr import AutoModel

    os.environ.setdefault("MODELSCOPE_CACHE", os.path.join(R11, "eval_models"))
    asr = AutoModel(model="paraformer-zh", vad_model="fsmn-vad", disable_update=True)

    from resemblyzer import VoiceEncoder, preprocess_wav
    enc = VoiceEncoder("cpu", verbose=False)

    results = []
    for wav, scen, be, seed in EVAL_SET:
        path = os.path.join(REPO, wav)
        if not os.path.exists(path):
            print(f"missing {wav}", file=sys.stderr)
            return 1
        r = asr.generate(input=path)[0]
        hyp_raw = r["text"]
        ref_spoken = TEXTS[SCEN_TEXT[scen]]
        cer_v = jiwer_cer(normalize_simple(ref_spoken), normalize_simple(hyp_raw))
        # acoustic
        x, sr = sf.read(path, dtype="float32")
        if x.ndim > 1:
            x = x.mean(axis=1)
        dur = len(x) / sr
        clip = float((np.abs(x) >= 0.999).mean())
        silence = float((np.abs(x) < 0.005).mean())
        wav16k = preprocess_wav(path)
        emb = enc.embed_utterance(wav16k)
        results.append({"wav": wav, "scenario": scen, "backend": be, "seed": seed,
                        "asr_raw": hyp_raw, "cer_vs_spoken": round(float(cer_v), 4),
                        "duration_s": round(dur, 3), "clipping_ratio": round(clip, 5),
                        "silence_ratio": round(silence, 4),
                        "embedding_norm": float(np.linalg.norm(emb)), "_emb": emb.tolist()})
        print(f"{scen} {be} seed{seed}: CER={cer_v:.4f} dur={dur:.1f}s clip={clip:.4f} sil={silence:.3f}")

    # pair evaluations: candidate vs official of the same scenario+seed
    pairs = []
    by_key = {(r["scenario"], r["seed"]): r for r in results}
    for (scen, seed), row in by_key.items():
        off = next(r for r in results if r["scenario"] == scen and r["seed"] == seed and r["backend"] == "B1")
        for cand in [r for r in results if r["scenario"] == scen and r["seed"] == seed and r["backend"] != "B1"]:
            sim = float(np.dot(np.array(off["_emb"]), np.array(cand["_emb"])) /
                       (np.linalg.norm(off["_emb"]) * np.linalg.norm(cand["_emb"])))
            pairs.append({
                "scenario": scen, "seed": seed, "official": off["backend"], "candidate": cand["backend"],
                "delta_CER": round(cand["cer_vs_spoken"] - off["cer_vs_spoken"], 4),
                "speaker_similarity": round(sim, 4),
                "duration_ratio": round(cand["duration_s"] / off["duration_s"], 4),
                "clipping_increase": round(cand["clipping_ratio"] - off["clipping_ratio"], 5),
                "silence_ratio_diff": round(abs(cand["silence_ratio"] - off["silence_ratio"]), 4),
                "asr_identical": cand["asr_raw"] == off["asr_raw"],
            })
    for r in results:
        r.pop("_emb")
    out = {"schema": "QTT-GRAPH-1.1/objective-quality/1.0", "thresholds_frozen": THRESHOLDS,
           "references": {k: TEXTS[v] for k, v in SCEN_TEXT.items()},
           "normalization": "fullwidth->half, lowercase, keep [0-9a-z\\u4e00-\\u9fff] only; CER vs SPOKEN text (dict applied)",
           "results": results, "pairs": pairs}
    os.makedirs(REPORTS, exist_ok=True)
    json.dump(out, open(os.path.join(REPORTS, "OBJECTIVE_QUALITY_RESULTS.json"), "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("\npairs:")
    for p in pairs:
        print(" ", json.dumps(p, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
