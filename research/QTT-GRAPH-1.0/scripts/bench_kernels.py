#!/usr/bin/env python
"""bench_kernels.py — QTT-GRAPH-1.0 / R3: where does graph-replay time go on
Windows gfx1100? Per-op cost of the official decode building blocks, eager vs
inside a HIP graph, on real module instances (real shapes / real weights).

Motivation: the captured predictor frame (15 steps, ~6000 small kernels) costs
~31 ms per replay although its weight traffic needs only ~3 ms at DRAM speed.
This script attributes that time to op classes and measures the per-kernel floor.

Usage: .venv/Scripts/python.exe bench_kernels.py
Output: research/QTT-GRAPH-1.0/evidence/r3/kernel_cost.json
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
from qtt import BUCKETS, TalkerStepRunner, ensure_runnable_attention  # noqa: E402
from qtt.core import capture_graph  # noqa: E402

EV = os.path.join(MISSION, "evidence", "r3")
DEV, DT = "cuda", torch.bfloat16
N = 200


def eager_ms(fn, n=N):
    fn(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / n


def graph_ms(fn, n=N):
    def body():
        for _ in range(n):
            fn()
    g = capture_graph(body, warmup=1)
    g.replay(); torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) * 1e3 / (5 * n)


def main() -> int:
    platform = ensure_runnable_attention()
    tts = loader.load("voice-design")
    tk = tts.model.talker
    pred = tk.code_predictor
    res = {"platform": platform, "torch": torch.__version__, "ops": []}

    def add(name, fn, per_frame=None, note=""):
        e, g = eager_ms(fn), graph_ms(fn)
        row = {"op": name, "eager_us": round(e * 1e3, 1), "graph_us": round(g * 1e3, 1)}
        if per_frame:
            row["per_frame"] = per_frame
            row["frame_ms_graph"] = round(g * per_frame, 2)
            row["frame_ms_eager"] = round(e * per_frame, 2)
        if note:
            row["note"] = note
        res["ops"].append(row)
        print(json.dumps(row), flush=True)
        os.makedirs(EV, exist_ok=True)
        json.dump(res, open(os.path.join(EV, "kernel_cost.json"), "w", encoding="utf-8"), indent=1)

    # ---- per-kernel floor ---------------------------------------------------
    t1 = torch.ones(1, device=DEV)
    add("tiny_inplace_mul [1]", lambda: t1.mul_(1.0), note="per-kernel node floor inside a graph")
    x1 = torch.randn(1, 1, 1024, device=DEV, dtype=DT)
    add("mul [1,1024] bf16", lambda: x1 * 1.0)
    add("to_float32 [1,1024]", lambda: x1.float())

    # ---- official building blocks -----------------------------------------
    from qwen_tts.core.models.modeling_qwen3_tts import (Qwen3TTSRMSNorm, apply_rotary_pos_emb,
                                                         apply_multimodal_rotary_pos_emb)
    ln1 = Qwen3TTSRMSNorm(1024).to(DEV).to(DT)
    ln2 = Qwen3TTSRMSNorm(2048).to(DEV).to(DT)
    add("RMSNorm hidden 1024 [1,1,1024]", lambda: ln1(x1), per_frame=15 * 5 * 2)
    x2 = torch.randn(1, 1, 2048, device=DEV, dtype=DT)
    add("RMSNorm hidden 2048 [1,1,2048]", lambda: ln2(x2), per_frame=28 * 2)
    qh = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)
    hln = Qwen3TTSRMSNorm(128).to(DEV).to(DT)
    add("RMSNorm head_dim 128 [1,16,1,128]", lambda: hln(qh), per_frame=15 * 5 * 2 + 28 * 2)

    pl = pred.model.layers[0]
    tl = tk.model.layers[0]
    add("Linear 1024->2048 (pred q)", lambda: pl.self_attn.q_proj(x1), per_frame=15 * 5)
    add("Linear 1024->1024 (pred k/v)", lambda: pl.self_attn.k_proj(x1), per_frame=15 * 5 * 2)
    add("Linear 2048->1024 (pred o)", lambda: pl.self_attn.o_proj(x2), per_frame=15 * 5)
    add("Linear 1024->3072 (pred mlp gate/up)", lambda: pl.mlp.gate_proj(x1), per_frame=15 * 5 * 2)
    x3 = torch.randn(1, 1, 3072, device=DEV, dtype=DT)
    add("Linear 3072->1024 (pred mlp down)", lambda: pl.mlp.down_proj(x3), per_frame=15 * 5)
    add("Linear 1024->2048 (pred lm_head)", lambda: pred.lm_head[0](x1), per_frame=15)
    add("Linear 2048->1024 (small_to_mtp)", lambda: pred.small_to_mtp_projection(x2), per_frame=15)
    add("Linear 2048->2048 (talker q/o)", lambda: tl.self_attn.q_proj(x2), per_frame=28 * 2)
    add("Linear 2048->1024 (talker k/v)", lambda: tl.self_attn.k_proj(x2), per_frame=28 * 2)
    add("Linear 2048->6144 (talker mlp gate/up)", lambda: tl.mlp.gate_proj(x2), per_frame=28 * 2)
    x6 = torch.randn(1, 1, 6144, device=DEV, dtype=DT)
    add("Linear 6144->2048 (talker mlp down)", lambda: tl.mlp.down_proj(x6), per_frame=28)
    add("Linear 2048->3072 (codec_head)", lambda: tk.codec_head(x2), per_frame=1)

    # rope
    rot_p, pos_p = pred.model.rotary_emb, torch.tensor([[2]], device=DEV)
    pq = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)

    def rope_p():
        c, s = rot_p(x1, pos_p)
        return apply_rotary_pos_emb(pq, pq, c, s)
    add("pred RoPE (rotary_emb + apply)", rope_p, per_frame=15 * 5)
    rot_t = tk.model.rotary_emb
    pos3 = torch.full((3, 1, 1), 264, dtype=torch.long, device=DEV)   # talker rope takes (3, bs, seq)

    def rope_t():
        c, s = rot_t(x2, pos3)
        return apply_multimodal_rotary_pos_emb(pq, pq, c, s, [24, 20, 20], True)
    add("talker mRoPE (rotary_emb + apply interleaved)", rope_t, per_frame=28)

    # attention
    k16 = torch.randn(1, 8, 16, 128, device=DEV, dtype=DT)
    v16 = torch.randn_like(k16)
    add("SDPA MATH GQA decode kv=16 (pred)", lambda: F.scaled_dot_product_attention(pq, k16, v16, enable_gqa=True),
        per_frame=15 * 5)
    k264 = torch.randn(1, 8, 264, 128, device=DEV, dtype=DT)
    v264 = torch.randn_like(k264)
    add("SDPA MATH GQA decode kv=264 (talker)", lambda: F.scaled_dot_product_attention(pq, k264, v264, enable_gqa=True),
        per_frame=28)
    for cap in (512, 4096):
        kc = torch.randn(1, 8, cap, 128, device=DEV, dtype=DT)
        vc = torch.randn_like(kc)
        m = torch.zeros(1, 1, 1, cap, device=DEV, dtype=DT)
        add(f"SDPA MATH GQA masked static kv={cap}", lambda kc=kc, vc=vc, m=m: F.scaled_dot_product_attention(
            pq, kc, vc, attn_mask=m, enable_gqa=True), per_frame=28)

    # glue
    add("residual add [1,1,1024]", lambda: x1 + x1, per_frame=15 * 5 * 2)
    add("silu*up [1,1,3072]", lambda: F.silu(x3) * x3, per_frame=15 * 5)
    s16 = torch.randn(16, 16, device=DEV, dtype=DT)
    add("softmax [16,16]", lambda: F.softmax(s16, -1))
    e0 = torch.empty(1, 8, 2, 128, device=DEV, dtype=DT)
    add("cache cat [1,8,2..16,128]", lambda: torch.cat([e0, e0[:, :, :1]], dim=-2), per_frame=15 * 5 * 2)
    tok0 = torch.zeros(1, 1, dtype=torch.long, device=DEV)
    add("embedding lookup 1 token", lambda: pred.model.codec_embedding[0](tok0), per_frame=15 * 2)
    lg = torch.randn(1, 2048, device=DEV, dtype=DT)

    def sample():
        s = (lg / 0.9).float()
        thr = torch.topk(s, 50).values[..., -1:]
        return torch.multinomial(F.softmax(s.masked_fill(s < thr, torch.finfo(torch.float32).min), -1), 1)
    add("sample (temp+topk+softmax+multinomial) [1,2048]", sample, per_frame=15)

    # ---- whole official decoder layers --------------------------------------
    pcache_x = x1.clone()
    pos_row = torch.tensor([[2]], device=DEV)

    def pred_layer():
        pe = pred.model.rotary_emb(x1, pos_row)
        return pl(pcache_x, attention_mask=None, position_ids=pos_row, position_embeddings=pe)
    add("WHOLE predictor decoder layer (no cache)", pred_layer, per_frame=15 * 5)
    te = tk.model.rotary_emb(x2, pos3)
    tx2 = x2.clone()

    def talker_layer():
        return tl(tx2, attention_mask=torch.zeros(1, 1, 1, 512, device=DEV, dtype=DT),
                  position_ids=pos_row, position_embeddings=te)
    add("WHOLE talker decoder layer (static kv=512, no cache write)", talker_layer, per_frame=28)

    # ---- whole captured steps -----------------------------------------------
    from qtt import PredictorRunner
    GEN = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9,
               output_hidden_states=True, return_dict_in_generate=True)
    pr = PredictorRunner(pred, GEN)
    pr.build(False)
    g = pr._graphs["sample"]

    def rep():
        pr.in_buf.normal_()
        g.replay()
    r = {"op": "WHOLE predictor frame graph (15 steps)", "eager_us": round(eager_ms(lambda: pr.run_eager(pr.in_buf), 20) * 1e3, 1),
         "graph_us": round(graph_ms(rep, n=10) * 1e3, 1)}
    res["ops"].append(r); print(json.dumps(r), flush=True)

    prompt_len = 264
    for cap in (512, 1024, 4096):
        rn = TalkerStepRunner(tk, cap, None).build()
        rn.l0.fill_(prompt_len); rn.ctrl[1] = prompt_len + 5; rn.t_max.fill_(1)
        c = {"op": f"WHOLE talker step graph cap={cap} (predictor tokens supplied)", "graph_us": round(graph_ms(rn.graph.replay, n=20) * 1e3, 1)}
        res["ops"].append(c); print(json.dumps(c), flush=True)
        rn2 = TalkerStepRunner(tk, cap, pr).build()
        rn2.l0.fill_(prompt_len); rn2.ctrl[1] = prompt_len + 5; rn2.t_max.fill_(1)
        c = {"op": f"WHOLE fused frame graph cap={cap} (predictor 15 steps + talker step)", "graph_us": round(graph_ms(rn2.graph.replay, n=10) * 1e3, 1)}
        res["ops"].append(c); print(json.dumps(c), flush=True)

    os.makedirs(EV, exist_ok=True)
    with open(os.path.join(EV, "kernel_cost.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
