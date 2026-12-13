#!/usr/bin/env python
"""trace_official.py — QTT-GRAPH-1.0 / R1.3: record what the OFFICIAL path
actually does, step by step, on the real model, and save a fixed trajectory.

Records, for a short official generation (signature-preserving observers only):
  * the GenerationConfig + logits-processor list that HF builds for the talker
    loop and for the nested code-predictor loop (by wrapping
    GenerationMixin._get_logits_processor for the duration of the run),
  * every code-predictor forward: cache_position, generation_steps, shapes,
    past_key_values class and length, attention_mask object,
  * every talker decoder forward: cache_position, position_ids, mask shape,
    cache class and length,
  * the order of torch.multinomial calls (who samples, when),
  * a fixed trajectory for teacher-forced parity tests: codec codes, raw
    talker logits per step (fp32), raw predictor logits per frame/step (fp32).

Usage:
  .venv/Scripts/python.exe trace_official.py --attn sdpa_math --frames 6
"""
from __future__ import annotations

import argparse
import functools
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402
from transformers.generation.utils import GenerationMixin  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402

TEXT = "你有没有想过，我们的个人电脑，也可以成为一个人工智能实验室？"
INSTRUCT = ("A sophisticated female science documentary narrator in her early thirties, "
            "with a warm, silky, resonant mid-to-low register voice.")
EV = os.path.join(REPO, "research", "QTT-GRAPH-1.0", "evidence", "r1", "trace")
TRaj = os.path.join(REPO, "artifacts", "QTT-GRAPH-1.0", "trajectories")


def describe(x):
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        return {"type": "tensor", "shape": list(x.shape), "dtype": str(x.dtype),
                "min": float(x.float().min()), "max": float(x.float().max())}
    if isinstance(x, dict):
        return {"type": "dict", "keys": {k: describe(v) for k, v in x.items()}}
    return {"type": type(x).__name__}


def cache_len(pkv):
    try:
        return int(pkv.get_seq_length())
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attn", choices=["eager", "sdpa_math"], default="sdpa_math")
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)

    tts = loader.load("voice-design", **({"attn_implementation": "eager"} if a.attn == "eager" else {}))
    talker, pred = tts.model.talker, tts.model.talker.code_predictor
    trace = {"pred_steps": [], "talker_steps": [], "multinomial_calls": [], "processors": []}
    traj = {"talker_logits": [], "pred_logits": [], "codes": None}

    # ---- who gets which processors (talker loop vs nested predictor loop) ----
    orig_glp = GenerationMixin._get_logits_processor

    def glp(self, *args, **kwargs):
        res = orig_glp(self, *args, **kwargs)
        gc = kwargs.get("generation_config") or (args[0] if args else None)
        trace["processors"].append({
            "for": "predictor" if self is pred else ("talker" if self is talker else type(self).__name__),
            "generation_config": gc.to_diff_dict() if gc is not None else None,
            "processors": [type(p).__name__ for p in res],
            "suppress_tokens_n": len(getattr(res[-0], "suppress_tokens", []) or []) if res else 0})
        return res

    GenerationMixin._get_logits_processor = glp

    # ---- predictor forwards ----
    pred_fwd = pred.forward

    @functools.wraps(pred_fwd)
    def p_fwd(*args, **kwargs):
        cp = kwargs.get("cache_position")
        pk = kwargs.get("past_key_values")
        pre = {"generation_steps_in": kwargs.get("generation_steps"),
               "input_ids": describe(kwargs.get("input_ids")),
               "inputs_embeds": describe(kwargs.get("inputs_embeds")),
               "cache_position": cp.tolist() if cp is not None else None,
               "attention_mask": describe(kwargs.get("attention_mask")),
               "cache_class": type(pk).__name__ if pk is not None else None,
               "cache_len_before": cache_len(pk) if pk is not None else None}
        out = pred_fwd(*args, **kwargs)
        pre["generation_steps_out"] = out.generation_steps
        pre["logits"] = describe(out.logits)
        pre["cache_len_after"] = cache_len(out.past_key_values)
        trace["pred_steps"].append(pre)
        traj["pred_logits"].append(out.logits[:, -1, :].detach().float().cpu().clone())
        return out

    pred.forward = p_fwd

    # ---- talker forwards (whole Qwen3TTSTalkerForConditionalGeneration.forward) ----
    tk_fwd = talker.forward
    frame = {"t": 0}

    @functools.wraps(tk_fwd)
    def t_fwd(*args, **kwargs):
        out = tk_fwd(*args, **kwargs)
        trace["talker_steps"].append({
            "generation_step_in": kwargs.get("generation_step"), "generation_step_out": out.generation_step,
            "input_ids": describe(kwargs.get("input_ids")),
            "inputs_embeds": describe(kwargs.get("inputs_embeds")),
            "past_hidden": describe(kwargs.get("past_hidden")),
            "trailing_text_hidden": describe(kwargs.get("trailing_text_hidden")),
            "tts_pad_embed": describe(kwargs.get("tts_pad_embed")),
            "codec_ids": describe(out.hidden_states[1]) if isinstance(out.hidden_states, tuple) else None,
            "logits": describe(out.logits), "n_pred_steps_so_far": len(trace["pred_steps"])})
        traj["talker_logits"].append(out.logits[:, -1, :].detach().float().cpu().clone())
        return out

    talker.forward = t_fwd

    # ---- talker decoder forwards (Qwen3TTSTalkerModel.forward) ----
    tm_fwd = talker.model.forward

    @functools.wraps(tm_fwd)
    def tm(*args, **kwargs):
        cp, pk, pid, am = kwargs.get("cache_position"), kwargs.get("past_key_values"), \
            kwargs.get("position_ids"), kwargs.get("attention_mask")
        row = {"cache_position": cp.tolist() if cp is not None else None,
               "position_ids": [pid[i].flatten().tolist() for i in range(pid.shape[0])] if pid is not None else None,
               "attention_mask": describe(am), "cache_class": type(pk).__name__ if pk is not None else None,
               "cache_len_before": cache_len(pk) if pk is not None else None,
               "n_pred_steps_so_far": len(trace["pred_steps"])}
        out = tm_fwd(*args, **kwargs)
        row["cache_len_after"] = cache_len(out.past_key_values)
        row["last_hidden"] = describe(out.last_hidden_state)
        trace.setdefault("talker_model_steps", []).append(row)
        return out

    talker.model.forward = tm

    # ---- multinomial call order ----
    orig_multi = torch.multinomial

    def multi(*args, **kwargs):
        trace["multinomial_calls"].append({
            "n_pred_so_far": len(traj["pred_logits"]), "n_talker_so_far": len(traj["talker_logits"]),
            "shape": list(args[0].shape), "dtype": str(args[0].dtype)})
        return orig_multi(*args, **kwargs)

    torch.multinomial = multi
    try:
        torch.manual_seed(a.seed)
        wavs, sr = tts.generate_voice_design(text=TEXT, instruct=INSTRUCT, language="auto",
                                             max_new_tokens=a.frames)
    finally:
        torch.multinomial = orig_multi
        GenerationMixin._get_logits_processor = orig_glp

    # recover the exact codec tensor the official path decoded
    import soundfile as sf  # noqa: E402
    codes = tts.model.speech_tokenizer._last_decode_codes if hasattr(tts.model.speech_tokenizer, "_last_decode_codes") else None
    n_frames = len(traj["talker_logits"]) - 1
    meta = {k: v for k, v in trace.items() if k not in ("pred_steps", "talker_steps", "talker_model_steps")}
    meta["pred_steps_n"] = len(trace["pred_steps"])
    meta["talker_forwards_n"] = len(traj["talker_logits"])
    meta["talker_decode_forwards"] = n_frames
    meta["first_pred_steps"] = trace["pred_steps"][:3] + trace["pred_steps"][15:17] + trace["pred_steps"][-2:]
    meta["talker_steps"] = trace["talker_steps"][:3]
    meta["talker_model_steps"] = trace["talker_model_steps"][:3]
    meta["pred_generation_config_default"] = pred.generation_config.to_diff_dict()
    meta["talker_generation_config_default"] = talker.generation_config.to_diff_dict()
    meta["top_generation_config_default"] = tts.model.generation_config
    meta["attn_impl"] = {"talker": talker.config._attn_implementation,
                         "talker_model": talker.model.config._attn_implementation,
                         "pred": pred.config._attn_implementation, "pred_model": pred.model.config._attn_implementation}
    meta["rope_scaling"] = talker.config.rope_scaling
    meta["attn"] = a.attn
    os.makedirs(EV, exist_ok=True)
    os.makedirs(TRaj, exist_ok=True)
    json.dump(meta, open(os.path.join(EV, f"trace_{a.attn}.json"), "w", encoding="utf-8"), indent=1, default=str)
    torch.save({"talker_logits": torch.stack(traj["talker_logits"]),          # [T+1, 3072] fp32
                "pred_logits": torch.stack(traj["pred_logits"]).view(n_frames, 15, -1),  # [T, 15, 2048]
                "text": TEXT, "instruct": INSTRUCT, "seed": a.seed, "attn": a.attn},
               os.path.join(TRaj, f"trace_{a.attn}_seed{a.seed}.pt"))
    print(json.dumps(meta, indent=1, default=str)[:6000])
    print("talker_logits", torch.stack(traj["talker_logits"]).shape,
          "pred_logits", torch.stack(traj["pred_logits"]).shape)
    return 0


if __name__ == "__main__":
    sys.exit(main())
