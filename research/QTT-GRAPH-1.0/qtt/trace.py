"""qtt.trace — run the UNTOUCHED official path with signature-preserving observers and
return everything needed to teacher-force a candidate against it.

The official `generate_voice_design` is called as-is. Observers are plain
`functools.wraps` wrappers (HF introspects `inspect.signature(self.forward)`, so a
bare (*args, **kwargs) wrapper would change behaviour — see ledger R1-HARNESS-001).
They are removed in a `finally`, whatever happens.
"""
from __future__ import annotations

import functools
from typing import Any, Optional, Sequence

import numpy as np
import torch


def _kv(cache) -> list:
    return [(l.keys.detach().clone(), l.values.detach().clone()) for l in cache.layers]


def run_official(tts, *, text: str, instruct: Optional[str] = None, max_new_tokens: int, seed: int,
                 language: str = "auto", kv_at: Sequence[int] = (), clone_prompt=None) -> dict[str, Any]:
    """Official generation + trace.

    Returns
      prompt    the tensors the official top-level generate hands to talker.generate
      prefill   past_hidden / rope_deltas / last-position logits of the prefill forward
      steps     one entry per decode forward: token fed, past_hidden_in, codec_ids, logits
      pred_frames  one entry per frame: inputs_embeds, per-step raw logits [15, V]
      codes     the codec tensor the official path decoded ([T, 16])
      kv        {step_index: [(k, v) per layer]} snapshots after the given decode steps
    """
    talker, pred = tts.model.talker, tts.model.talker.code_predictor
    tr: dict[str, Any] = {"steps": [], "pred_frames": [], "kv": {}, "prompt": {}, "prefill": {}}
    cur: dict[str, Any] = {}

    pred_fwd, tk_fwd, tok_decode = pred.forward, talker.forward, tts.model.speech_tokenizer.decode

    @functools.wraps(pred_fwd)
    def p_fwd(*args, **kwargs):
        if kwargs.get("generation_steps") is None and kwargs.get("inputs_embeds") is not None:
            cur["frame"] = {"inputs_embeds": kwargs["inputs_embeds"].detach().clone(), "logits": []}
        out = pred_fwd(*args, **kwargs)
        if "frame" in cur:
            cur["frame"]["logits"].append(out.logits[:, -1, :].detach().float()[0].clone())
            if out.generation_steps == pred.config.num_code_groups - 1:
                f = cur.pop("frame")
                f["logits"] = torch.stack(f["logits"])
                f["tokens"] = out.logits.new_zeros(0)  # filled below from codec_ids
                tr["pred_frames"].append(f)
        return out

    @functools.wraps(tk_fwd)
    def t_fwd(*args, **kwargs):
        prefill = kwargs.get("inputs_embeds") is not None and kwargs["inputs_embeds"].shape[1] > 1
        row = {}
        if prefill:
            for k in ("inputs_embeds", "attention_mask", "trailing_text_hidden", "tts_pad_embed"):
                v = kwargs.get(k)
                tr["prompt"][k] = v.detach().clone() if v is not None else None
        else:
            row = {"token": int(kwargs["input_ids"][0, 0]),
                   "past_hidden_in": kwargs["past_hidden"].detach().clone()}
        out = tk_fwd(*args, **kwargs)
        if prefill:
            tr["prefill"] = {"past_hidden": out.past_hidden.detach().clone(),
                             "rope_deltas": talker.rope_deltas.detach().clone(),
                             "logits": out.logits[:, -1, :].detach().float()[0].clone(),
                             "kv": _kv(out.past_key_values), "l0": int(kwargs["inputs_embeds"].shape[1])}
        else:
            i = len(tr["steps"])
            row["codec_ids"] = out.hidden_states[1].detach().clone()
            row["logits"] = out.logits[:, -1, :].detach().float()[0].clone()
            if i in kv_at:
                row["kv"] = _kv(out.past_key_values)
            tr["steps"].append(row)
            if tr["pred_frames"]:
                tr["pred_frames"][-1]["tokens"] = row["codec_ids"][0, 1:].clone()
        return out

    @functools.wraps(tok_decode)
    def t_dec(*args, **kwargs):
        r = tok_decode(*args, **kwargs)
        items = args[0] if args else kwargs.get("x")
        tr["codes"] = items[0]["audio_codes"].detach().clone()
        return r

    pred.forward, talker.forward, tts.model.speech_tokenizer.decode = p_fwd, t_fwd, t_dec
    try:
        torch.manual_seed(seed)
        if clone_prompt is not None:
            wavs, sr = tts.generate_voice_clone(text=text, language=language, voice_clone_prompt=clone_prompt,
                                                max_new_tokens=max_new_tokens)
        else:
            wavs, sr = tts.generate_voice_design(text=text, instruct=instruct, language=language,
                                                 max_new_tokens=max_new_tokens)
    finally:
        pred.forward, talker.forward, tts.model.speech_tokenizer.decode = pred_fwd, tk_fwd, tok_decode
    tr["wav"] = np.asarray(wavs[0], dtype=np.float32)
    tr["sr"] = int(sr)
    return tr


def describe(x) -> Any:
    """Small JSON-safe description of a tensor / dict / other."""
    if x is None:
        return None
    if isinstance(x, torch.Tensor):
        f = x.float()
        return {"type": "tensor", "shape": list(x.shape), "dtype": str(x.dtype),
                "min": float(f.min()), "max": float(f.max())}
    if isinstance(x, dict):
        return {"type": "dict", "keys": {k: describe(v) for k, v in x.items()}}
    return {"type": type(x).__name__}
