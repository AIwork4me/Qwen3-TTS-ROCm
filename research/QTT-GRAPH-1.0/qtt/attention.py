"""qtt.attention — a GQA attention that never materialises the 16-head K/V copy.

Why: with a StaticCache the transformers sdpa path sees a 4D mask, so
`use_gqa_in_sdpa` is False and `repeat_kv` copies K and V to 16 heads on every
layer; the MATH backend then copies the transposed/scaled key again. Inside a graph
every one of those temporaries lives in the graph's private pool, which measured
~52 KB per cached token per layer (evidence/r3/graph_cost.json: 6 GB for one
capacity-4096 step graph). This function keeps K/V at 8 heads and folds the 2
query heads per kv-head into the GEMM's M dimension, so the per-step temporaries
are O(cap) instead of O(cap x heads x head_dim).

Numerics: same math as transformers' `eager_attention_forward` (fp32 softmax, bf16
probabilities, same (q, k, v) values) but the GEMMs are batched over 8 kv-heads
instead of 16, so results are NOT guaranteed bit-identical to the official path —
measured deviation is at bf16 ULP level (evidence/r3/fusion_probe.json). It is used
only inside the bucketed talker step graph, which is a non-bit-exact path anyway
(the official path attends over the exact cache length, the graph over a bucket).

Registered under a private name in the official `ALL_ATTENTION_FUNCTIONS`
registry and selected only while a step graph is being captured.
"""
from __future__ import annotations

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

NAME = "qtt_gqa"


def gqa_attention_forward(module, query, key, value, attention_mask=None, dropout=0.0, scaling=None,
                          is_causal=None, **kwargs):
    """query [B, H, S, D]; key/value [B, Hkv, L, D]; H % Hkv == 0.
    attention_mask: None, bool [.., S, L] (True = attend) or additive float [.., S, L].
    Returns (attn_output [B, S, H, D], None) — same layout as eager_attention_forward."""
    B, H, S, D = query.shape
    L, Hkv = key.shape[2], key.shape[1]
    g = H // Hkv
    scale = scaling if scaling is not None else D ** -0.5
    q = (query.view(B, Hkv, g, S, D) * scale).reshape(B * Hkv, g * S, D)
    scores = torch.bmm(q, key.transpose(-1, -2).reshape(B * Hkv, D, L)).view(B, Hkv, g, S, L)
    if attention_mask is not None:
        m = attention_mask[:, :, :, :L]                      # transformers slices to the key length
        if m.dtype == torch.bool:
            scores = scores.masked_fill(~m[:, None, None], torch.finfo(scores.dtype).min)
        else:
            scores = scores + m.to(scores.dtype)[:, None, None]
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.bmm(probs.view(B * Hkv, g * S, L), value.reshape(B * Hkv, L, D))
    return out.view(B, Hkv, g, S, D).permute(0, 3, 1, 2, 4).reshape(B, S, H, D).contiguous(), None


if NAME not in ALL_ATTENTION_FUNCTIONS._global_mapping:
    ALL_ATTENTION_FUNCTIONS.register(NAME, gqa_attention_forward)


class use_attention:
    """Context manager: select `name` as the attention implementation of ONE model's
    config (the instance's own config object), restore the previous value on exit."""

    def __init__(self, config, name: str):
        self.config, self.name, self.prev = config, name, None

    def __enter__(self):
        self.prev = self.config._attn_implementation
        self.config._attn_implementation = self.name
        return self

    def __exit__(self, *exc):
        self.config._attn_implementation = self.prev
        return False
