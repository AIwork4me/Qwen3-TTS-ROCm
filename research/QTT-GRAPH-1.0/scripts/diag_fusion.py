#!/usr/bin/env python
"""diag_fusion.py — QTT-GRAPH-1.0 / R9 gate: which cheaper formulations exist in
THIS environment (no Triton, no Inductor GPU codegen, no native compiler)?

  A. fused RMSNorm primitive: does torch.nn.functional.rms_norm run as one kernel
     here, and how far is it from the official Qwen3TTSRMSNorm op sequence?
  B. GQA attention without materialising 16-head K/V (broadcast bmm on the 8
     kv-heads): time / memory / numerics vs the SDPA MATH path, per cache length
  C. the cap=8192 cliff: SDPA MATH wall time vs kv length
  D. precomputed RoPE table vs on-the-fly rotary embedding: bit-exact?

Output: research/QTT-GRAPH-1.0/evidence/r3/fusion_probe.json
"""
from __future__ import annotations

import json
import os
import sys
import time

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import ensure_runnable_attention  # noqa: E402
from qtt.core import capture_graph  # noqa: E402

EV = os.path.join(MISSION, "evidence", "r3")
DEV, DT = "cuda", torch.bfloat16


def graph_us(fn, n=200):
    def body():
        for _ in range(n):
            fn()
    g = capture_graph(body, warmup=1)
    g.replay(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    return round((time.perf_counter() - t0) * 1e6 / (5 * n), 1)


def pool_mb(fn):
    torch.cuda.synchronize()
    m = torch.cuda.memory_allocated()
    g = capture_graph(fn, warmup=0)
    mb = round((torch.cuda.memory_allocated() - m) / 2**20, 1)
    del g
    return mb


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    pred = tk.code_predictor

    # ---------------- A. RMSNorm ----------------
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSRMSNorm
    out = {}
    for name, mod in (("pred_hidden_1024", pred.model.layers[0].input_layernorm),
                      ("talker_hidden_2048", tk.model.layers[0].input_layernorm),
                      ("head_dim_128", tk.model.layers[0].self_attn.q_norm)):
        shape = tuple(mod.weight.shape)
        x = torch.randn(1, 1, *shape, device=DEV, dtype=DT) * 3 if len(shape) == 1 and shape[0] > 256 \
            else torch.randn(1, 16, 1, *shape, device=DEV, dtype=DT)
        ref = mod(x)
        has = hasattr(F, "rms_norm")
        row = {"official_us": graph_us(lambda: mod(x)), "torch_rms_norm_available": has}
        if has:
            y = F.rms_norm(x, shape, mod.weight, mod.variance_epsilon)
            row.update({"torch_rms_norm_us": graph_us(lambda: F.rms_norm(x, shape, mod.weight, mod.variance_epsilon)),
                        "bit_exact": bool(torch.equal(y, ref)),
                        "frac_1ulp": round(float((y != ref).float().mean()), 6),
                        "max_abs": float((y.float() - ref.float()).abs().max())})
        out[name] = row
        print("A", name, json.dumps(row), flush=True)
    res["A_rmsnorm"] = out
    os.makedirs(EV, exist_ok=True)
    json.dump(res, open(os.path.join(EV, "fusion_probe.json"), "w", encoding="utf-8"), indent=1)

    # ---------------- B. GQA attention without expansion ----------------
    q = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)
    out = {}
    for L in (16, 264, 512, 1024, 2048, 4096, 6000, 8192):
        k = torch.randn(1, 8, L, 128, device=DEV, dtype=DT)
        v = torch.randn_like(k)
        mask = torch.zeros(1, 1, 1, L, device=DEV, dtype=DT)
        s = 128 ** -0.5

        def sdpa():
            return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)

        def gqa():                                  # 8 kv-heads x 2 query heads, no 16-head copy
            qq = (q.view(1, 8, 2, 128) * s).reshape(8, 2, 1, 128)       # query head h = kv_head*2 + j
            sc = torch.matmul(qq, k[0].transpose(-1, -2)[:, None]) + mask.view(1, 1, 1, L)
            p = torch.softmax(sc.float(), -1).to(DT)
            return torch.matmul(p, v[0][:, None]).reshape(1, 16, 1, 128)

        def eager():                                # transformers eager_attention_forward
            from transformers.integrations.sdpa_attention import repeat_kv
            kk, vv = repeat_kv(k, 2), repeat_kv(v, 2)
            w = torch.matmul(q, kk.transpose(2, 3)) * s
            w = torch.softmax(w + mask, -1, dtype=torch.float32).to(q.dtype)
            return torch.matmul(w, vv).transpose(1, 2).contiguous().transpose(1, 2)

        r_s, r_g, r_e = sdpa(), gqa(), eager()
        row = {"kv": L, "sdpa_math_us": graph_us(sdpa, 40), "gqa_broadcast_us": graph_us(gqa, 40),
               "eager_attention_us": graph_us(eager, 40),
               "sdpa_pool_kb_per_call": round(pool_mb(sdpa) * 1024, 1),
               "gqa_pool_kb_per_call": round(pool_mb(gqa) * 1024, 1),
               "eager_pool_kb_per_call": round(pool_mb(eager) * 1024, 1),
               "gqa_vs_sdpa_max_abs": float((r_g.float() - r_s.float()).abs().max()),
               "eager_vs_sdpa_max_abs": float((r_e.float() - r_s.float()).abs().max()),
               "gqa_vs_eager_bit_exact": bool(torch.equal(r_g, r_e))}
        out[str(L)] = row
        print("B", json.dumps(row), flush=True)
    res["B_attention"] = out

    # ---------------- C. cliff localisation (SDPA MATH vs kv) ----------------
    out = {}
    for L in (4096, 4608, 5120, 5632, 6144, 6656, 7168, 7680, 8192):
        k = torch.randn(1, 8, L, 128, device=DEV, dtype=DT)
        mask = torch.zeros(1, 1, 1, L, device=DEV, dtype=DT)
        out[str(L)] = graph_us(lambda: F.scaled_dot_product_attention(q, k, k, attn_mask=mask, enable_gqa=True), 20)
    res["C_sdpa_cliff_us"] = out
    print("C", json.dumps(out), flush=True)

    # ---------------- D. RoPE table ----------------
    rot = pred.model.rotary_emb
    C = 4096
    pos_all = torch.arange(C, device=DEV).view(1, C)
    cos_t, sin_t = rot(x := torch.zeros(1, C, 1, device=DEV, dtype=DT), pos_all)   # [1, C, 128] bf16
    exact = True
    worst = 0.0
    for p in (0, 1, 2, 15, 255, 264, 1000, 4095):
        c, s = rot(x[:, :1], torch.tensor([[p]], device=DEV))
        exact &= bool(torch.equal(c[0, 0], cos_t[0, p]) and torch.equal(s[0, 0], sin_t[0, p]))
    rot_t = tk.model.rotary_emb
    pos3 = torch.arange(C, device=DEV).view(1, C).expand(3, 1, C)
    ct, st = rot_t(torch.zeros(1, C, 1, device=DEV, dtype=DT), pos3)
    exact_t = True
    for p in (0, 1, 264, 1000, 4095):
        c, s = rot_t(torch.zeros(1, 1, 1, device=DEV, dtype=DT), torch.full((3, 1, 1), p, dtype=torch.long, device=DEV))
        exact_t &= bool(torch.equal(c[:, 0, 0], ct[:, 0, p]) and torch.equal(s[:, 0, 0], st[:, 0, p]))   # cos is [3, bs, seq, hd]
    pos1 = torch.tensor([[5]], device=DEV)
    xt = torch.zeros(1, 1, 1, device=DEV, dtype=DT)
    pos3one = torch.full((3, 1, 1), 5, dtype=torch.long, device=DEV)
    res["D_rope_table"] = {"predictor_bit_exact": exact, "talker_bit_exact": exact_t,
                           "rotary_call_us_pred": graph_us(lambda: rot(x[:, :1], pos1)),
                           "rotary_call_us_talker": graph_us(lambda: rot_t(xt, pos3one)),
                           "table_row_gather_us": graph_us(lambda: (cos_t[0, 5], sin_t[0, 5]))}
    print("D", json.dumps(res["D_rope_table"]), flush=True)

    os.makedirs(EV, exist_ok=True)
    with open(os.path.join(EV, "fusion_probe.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
