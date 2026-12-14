#!/usr/bin/env python
"""export_structure.py — PUB03 model structure + codec-frame execution JSONs.

Sources (read-only):
  models/Qwen3-TTS-12Hz-1.7B-VoiceDesign/config.json   (real model snapshot)
  research/QTT-GRAPH-1.0/evidence/r1/trace/trace_sdpa_math.json  (semantic execution trace)
  research/QTT-GRAPH-1.0/evidence/r3/verify_sdpa_math.json       (T1/T9 forward counts)
Writes education/qwen3-tts-hip-graph/data/{model_structure,codec_frame_execution,
predictor_15_steps}.json
"""
from __future__ import annotations

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
PUB = os.path.dirname(HERE)
DATA = os.path.join(PUB, "data")
MODEL_CFG = r"C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm\models\Qwen3-TTS-12Hz-1.7B-VoiceDesign\config.json"


def main() -> int:
    d = json.load(open(MODEL_CFG, encoding="utf-8"))
    tk = d["talker_config"]
    cp = tk["code_predictor_config"]
    structure = {
        "schema": "qtt-pub/model-structure/1.0",
        "model_id": "Qwen3-TTS-12Hz-1.7B-VoiceDesign",
        "architectures": d["architectures"],
        "talker": {"hidden_size": tk["hidden_size"], "num_hidden_layers": tk["num_hidden_layers"],
                   "num_attention_heads": tk["num_attention_heads"],
                   "num_key_value_heads": tk["num_key_value_heads"], "head_dim": tk["head_dim"],
                   "intermediate_size": tk["intermediate_size"], "vocab_size": tk["vocab_size"],
                   "num_code_groups": tk["num_code_groups"], "hidden_act": tk["hidden_act"],
                   "text_hidden_size": tk["text_hidden_size"], "text_vocab_size": tk["text_vocab_size"],
                   "codec_eos_token_id": tk["codec_eos_token_id"],
                   "codec_bos_id": tk["codec_bos_id"], "codec_pad_id": tk["codec_pad_id"]},
        "code_predictor": {"hidden_size": cp["hidden_size"], "num_hidden_layers": cp["num_hidden_layers"],
                           "num_attention_heads": cp["num_attention_heads"],
                           "num_key_value_heads": cp["num_key_value_heads"], "head_dim": cp["head_dim"],
                           "intermediate_size": cp["intermediate_size"], "vocab_size": cp["vocab_size"],
                           "num_code_groups": cp["num_code_groups"]},
        "speech_tokenizer": {"model_type": "qwen3_tts_tokenizer_12hz", "frame_rate_hz": 12.5,
                             "sample_rate_hz": 24000, "samples_per_frame": 1920,
                             "note": "Qwen3TTSTokenizerV2Model; decode = codec tokens -> waveform"},
        "conditioning": {
            "voice_design": "voice description (natural language) encoded by the talker text path "
                            "(F01 V4.0 description) + optional pronunciation dictionary",
            "base_icl": "voice clone prompt (reference wav + transcript) encoded once per request"},
        "source_commit": "a735a3b (remote main); config.json from local snapshot 1fb7c3d2...",
    }

    tr = json.load(open(os.path.join(REPO, "research", "QTT-GRAPH-1.0", "evidence", "r1", "trace",
                                     "trace_sdpa_math.json"), encoding="utf-8"))
    frame_exec = {
        "schema": "qtt-pub/codec-frame-execution/1.0",
        "one_codec_frame": {
            "model_forwards": 16,
            "talker_decode_steps": 1, "predictor_steps": 15,
            "evidence": "research/QTT-GRAPH-1.0/evidence/r3/verify_sdpa_math.json (T1/T9) + "
                        "evidence/r1/trace/trace_sdpa_math.json (pred_steps_n vs talker_forwards_n)",
            "pred_steps_in_trace": tr.get("pred_steps_n"),
            "talker_forwards_in_trace": tr.get("talker_forwards_n"),
            "talker_decode_forwards": tr.get("talker_decode_forwards"),
        },
        "pipeline": ["prompt prefill (talker over text conditioning)",
                     "per frame: talker step -> first codec token; predictor 15 steps -> remaining "
                     "groups; frame tokens [16] appended to the codes matrix",
                     "EOS: codec_eos_token_id 2150 on group 0 (natural termination)",
                     "speech tokenizer decode: codes [frames,16] -> PCM 24 kHz"],
        "sampling_positions": ["talker: official logits processors + multinomial (per frame)",
                               "predictor: official nested generate, multinomial per step (15/frame)"],
        "kv_cache": {"official": "DynamicCache grown per step (talker) / fresh DynamicCache per "
                                 "frame nested generate (predictor)",
                     "graph_path": "StaticCache capacity buckets 256..8192, in-place updates, "
                                   "device-built 4D additive mask (qtt/core.py:308-313, 353)"},
        "frame_rates": {"frames_per_s": 12.5, "audio_per_frame_s": 0.08,
                        "model_forwards_per_s_eager_frame": 16 * 12.5},
    }

    pred_steps = {
        "schema": "qtt-pub/predictor-15-steps/1.0",
        "n_steps": 15,
        "why_15": "num_code_groups=16: the talker emits group 0; the code predictor generates "
                  "groups 1..15 (config talker_config.num_code_groups)",
        "official_call": "talker.code_predictor.generate(max_new_tokens=15, do_sample=..., "
                         "temperature=..., top_p=..., top_k=...) (nested HF _sample loop)",
        "graph_capture": "PredictorRunner.frame unrolls the official _sample sequence on the "
                         "official modules (qtt/core.py:216-245); captured as ONE graph "
                         "(PredictorRunner.build), replayed once per frame in F2, or fused into "
                         "the single step graph in F4",
        "sampling": "official TemperatureLogitsWarper + TopKLogitsWarper + multinomial, in-graph "
                    "(RNG stream equivalence proven: qts02_rng_stream.json)",
        "share_of_frame_time": "76-80% of official frame time (historical T9 microbench: predictor "
                               "91.6 ms vs official frame ~110-121 ms)",
    }

    for name, obj in (("model_structure.json", structure),
                      ("codec_frame_execution.json", frame_exec),
                      ("predictor_15_steps.json", pred_steps)):
        with open(os.path.join(DATA, name), "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=1, ensure_ascii=False)
        print("written data/" + name)
    return 0


if __name__ == "__main__":
    main()
