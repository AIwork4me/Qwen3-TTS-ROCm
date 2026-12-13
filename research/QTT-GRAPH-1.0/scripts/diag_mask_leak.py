#!/usr/bin/env python
"""diag_mask_leak.py — does qtt.attention (GQA broadcast) ignore masked K/V rows exactly?
Compare against transformers' eager attention and torch MATH SDPA on the same inputs,
eager and inside a captured graph, with the masked rows either zero or garbage.

Output: research/QTT-GRAPH-1.0/evidence/r3/mask_leak.json
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qtt import hard_exit, ensure_runnable_attention  # noqa: E402
from qtt.attention import gqa_attention_forward  # noqa: E402
from qtt.core import capture_graph  # noqa: E402
from transformers.integrations.sdpa_attention import repeat_kv  # noqa: E402

DEV, DT = "cuda", torch.bfloat16
CAP, N = 512, 265


def eager(module=None, q=None, k=None, v=None, mask=None, scaling=None):
    kk, vv = repeat_kv(k, 2), repeat_kv(v, 2)
    w = torch.matmul(q, kk.transpose(2, 3)) * scaling
    w = torch.softmax(w + mask, -1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(w, vv).transpose(1, 2).contiguous()


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    torch.manual_seed(0)
    q = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)
    k0 = torch.randn(1, 8, CAP, 128, device=DEV, dtype=DT)
    v0 = torch.randn(1, 8, CAP, 128, device=DEV, dtype=DT)
    kp = torch.arange(CAP, device=DEV)
    zero, neg = torch.zeros((), dtype=DT, device=DEV), torch.full((), torch.finfo(DT).min, dtype=DT, device=DEV)
    pos = torch.tensor([N], device=DEV)
    mask = torch.where(kp <= pos, zero, neg).view(1, 1, 1, CAP)
    fns = {"qtt_gqa": lambda k, v: gqa_attention_forward(None, q, k, v, mask, scaling=128 ** -0.5)[0].transpose(1, 2),
           "eager": lambda k, v: eager(None, q, k, v, mask, 128 ** -0.5),
           "sdpa_math": lambda k, v: F.scaled_dot_product_attention(q, repeat_kv(k, 2), repeat_kv(v, 2), attn_mask=mask)}
    for name, fn in fns.items():
        row = {}
        with torch.no_grad():
            clean = fn(k0, v0)
            row["run_to_run_equal"] = bool(torch.equal(clean, fn(k0, v0)))
            kg, vg = k0.clone(), v0.clone()
            kg[:, :, N + 1:] = torch.randn_like(kg[:, :, N + 1:]) * 3
            vg[:, :, N + 1:] = torch.randn_like(vg[:, :, N + 1:]) * 3
            row["garbage_after_pos_equal"] = bool(torch.equal(clean, fn(kg, vg)))
            row["garbage_max_abs"] = float((clean.float() - fn(kg, vg).float()).abs().max())
            kh, vh = k0.clone(), v0.clone()
            kh[:, :, N + 1:] = float("inf")
            vh[:, :, N + 1:] = float("nan")
            row["inf_nan_after_pos_equal"] = bool(torch.equal(clean, fn(kh, vh)))
            # captured graph: the cache tensors are static, garbage is written between replays
            ks, vs = k0.clone(), v0.clone()
            g = capture_graph(lambda: fn(ks, vs), warmup=1)
            g.replay(); torch.cuda.synchronize(); a = torch.empty(1, 16, 1, 128, device=DEV, dtype=DT); a.copy_(fn(ks, vs)) if False else None
            out_holder = {}

            def body():
                out_holder["o"] = fn(ks, vs)

            g = capture_graph(body, warmup=1)
            g.replay(); torch.cuda.synchronize(); o1 = out_holder["o"].clone()
            ks[:, :, N + 1:] = 5.0; vs[:, :, N + 1:] = -7.0
            g.replay(); torch.cuda.synchronize(); o2 = out_holder["o"].clone()
            row["graph_replay_equal_after_garbage_write"] = bool(torch.equal(o1, o2))
            row["graph_vs_eager"] = float((o1.float() - clean.float()).abs().max())
        res[name] = row
        print(name, json.dumps(row), flush=True)
    # how does a masked row look
    s = (torch.bmm(q.view(1, 8, 2, 1, 128).reshape(8, 2, 128), k0[0].transpose(-1, -2)) * 128 ** -0.5).view(1, 8, 2, 1, CAP)
    sm = s + mask.to(DT)[:, :, :, None, :]
    p = torch.softmax(sm.float(), -1)
    res["masked_prob_max"] = float(p[:, :, :, :, N + 1:].max())
    res["masked_prob_min_allowed_max"] = float(p[:, :, :, :, :N + 1].min())
    res["masked_score_max"] = float(sm[:, :, :, :, N + 1:].max())
    print(json.dumps({k: res[k] for k in ("masked_prob_max", "masked_prob_min_allowed_max", "masked_score_max")}))
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "mask_leak.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
