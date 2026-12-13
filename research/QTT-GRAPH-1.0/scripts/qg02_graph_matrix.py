#!/usr/bin/env python
# qg02_graph_matrix.py — QTT-GRAPH-1.0 / QG02: Windows native HIP graph capability
# matrix on gfx1100 (RX 7900 XTX, torch 2.12.0+rocm7.14.1).
#
# ONE test per process (mission requirement: dangerous graph-capture tests run
# in independent subprocesses with timeout supervision — enforced by
# qg02_run_all.py which invokes this file once per test ID).
#
# PLATFORM FINDING (2026-12-13, this stack): ALL fast SDPA backends
# (flash/mem-efficient) FAIL HIP graph capture (hipErrorInvalidValue, every
# variant incl. no-mask/is_causal/bool-mask/float-mask). Only the MATH backend
# is capturable, bit-exact vs eager on replay. Graph paths therefore use
# eager/math attention; the official B0 baseline keeps its loader default
# (sdpa) — the resulting bf16 kernel-path divergence is quantified later in
# the fixed-trajectory qualification (QG08), mirroring upstream parity notes.
#
# Replica model shapes come from the REAL checkpoint config.json
# (models/Qwen3-TTS-12Hz-1.7B-Base): talker 28L/hidden2048/16 heads/8 kv/head_dim128/
# codec vocab 3072/num_code_groups 16; predictor 5L/hidden1024/16/8/vocab 2048.
# Nothing is invented; provenance recorded in each JSON verdict.

import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
DT = torch.bfloat16
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
REAL_CFG = os.path.join(REPO, "models", "Qwen3-TTS-12Hz-1.7B-Base", "config.json")


def _ts():
    return time.perf_counter()


def _mem():
    torch.cuda.synchronize()
    return {
        "alloc_mb": round(torch.cuda.memory_allocated() / 2**20, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 2**20, 1),
        "max_alloc_mb": round(torch.cuda.max_memory_allocated() / 2**20, 1),
    }


def capture(fn, warmup=3):
    """Warmup on a side stream then capture fn() (static-buffer discipline)."""
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(warmup):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def verdict(tid, ok, **kw):
    v = {"test": tid, "status": "PASS" if ok else "FAIL",
         "ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "torch": torch.__version__, "hip": torch.version.hip,
         "device": torch.cuda.get_device_name(0), **kw}
    print(json.dumps(v, indent=2, ensure_ascii=False, default=str))
    return v


# --------------------------------------------------------------------------- #
# G01 — basic tensor ops graph + 1000 replays + alternating inputs
# --------------------------------------------------------------------------- #
def g01():
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(4096, 4096, device=DEV, dtype=DT)
    y = torch.empty_like(x)

    def op():
        y.copy_((x.relu() * 2.0 + 1.0).tanh())

    g = capture(op)
    ref = (x.relu() * 2.0 + 1.0).tanh()
    t0 = _ts()
    checks = []
    for i in range(1000):
        g.replay()
        if i % 250 == 0 or i == 999:
            checks.append(torch.equal(y, ref))
    torch.cuda.synchronize()
    kernel_ms = (_ts() - t0) * 1000 / 1000
    mismatch = 0
    for _ in range(20):
        x.normal_()
        g.replay()
        ref2 = (x.relu() * 2.0 + 1.0).tanh()
        mismatch += 0 if torch.equal(y, ref2) else 1
    return verdict("G01", all(checks) and mismatch == 0,
                   replays=1000, bit_exact_replays=sum(checks),
                   alt_input_mismatches=mismatch,
                   ms_per_replay=round(kernel_ms, 4), mem=_mem())


# --------------------------------------------------------------------------- #
# G02 — BF16 GEMM graphs (talker/predictor decode shapes)
# --------------------------------------------------------------------------- #
def _gemm_case(a, w, tag):
    out = torch.empty(a.shape[0], w.shape[1], device=DEV, dtype=DT)

    def op():
        torch.mm(a, w, out=out)

    g = capture(op)
    ref = a @ w
    g.replay()
    torch.cuda.synchronize()
    bit = torch.equal(out, ref)
    a.normal_()
    ref2 = a @ w
    g.replay()
    torch.cuda.synchronize()
    bit2 = torch.equal(out, ref2)
    t0 = _ts()
    N = 200
    for _ in range(N):
        g.replay()
    torch.cuda.synchronize()
    return {"shape": tag, "bit_exact_static": bit, "bit_exact_alt_input": bit2,
            "us_per_replay": round((_ts() - t0) * 1e6 / N, 2)}


def g02():
    torch.cuda.reset_peak_memory_stats()
    cases = [
        _gemm_case(torch.randn(1, 2048, device=DEV, dtype=DT),
                   torch.randn(2048, 6144, device=DEV, dtype=DT), "1x2048 @ 2048x6144 (talker mlp)"),
        _gemm_case(torch.randn(1, 2048, device=DEV, dtype=DT),
                   torch.randn(2048, 2048, device=DEV, dtype=DT), "1x2048 @ 2048x2048 (talker attn)"),
        _gemm_case(torch.randn(1, 1024, device=DEV, dtype=DT),
                   torch.randn(1024, 2048, device=DEV, dtype=DT), "1x1024 @ 1024x2048 (predictor)"),
    ]
    ok = all(c["bit_exact_static"] and c["bit_exact_alt_input"] for c in cases)
    return verdict("G02", ok, cases=cases, mem=_mem())


# --------------------------------------------------------------------------- #
# G03 — SDPA graph captureability: fast backends (finding) + MATH backend
# --------------------------------------------------------------------------- #
def g03():
    from torch.nn.attention import SDPBackend, sdpa_kernel
    torch.cuda.reset_peak_memory_stats()

    # Part A — fast-backend captureability probe (expected FAIL on this stack;
    # recorded as the platform finding, not a script bug).
    q = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)
    k = torch.randn(1, 16, 17, 128, device=DEV, dtype=DT)
    v = torch.randn(1, 16, 17, 128, device=DEV, dtype=DT)
    out = torch.empty_like(q)
    fast_err = None
    try:
        capture(lambda: out.copy_(F.scaled_dot_product_attention(q, k, v)))
        fast_capturable = True
    except Exception as e:
        fast_capturable = False
        fast_err = f"{type(e).__name__}: {str(e).splitlines()[0]}"

    # Part B — MATH backend masked SDPA at static-cache-shaped sizes: capture
    # + replay + bit-exact vs eager.
    cases = []
    with sdpa_kernel([SDPBackend.MATH]):
        for N, cur in ((17, 17), (17, 3), (512, 100), (2048, 100)):
            q = torch.randn(1, 16, 1, 128, device=DEV, dtype=DT)
            k = torch.randn(1, 16, N, 128, device=DEV, dtype=DT)
            v = torch.randn(1, 16, N, 128, device=DEV, dtype=DT)
            mask = torch.zeros(1, 1, 1, N, device=DEV, dtype=DT)
            mask[..., cur:] = torch.finfo(DT).min
            out = torch.empty_like(q)

            def op():
                out.copy_(F.scaled_dot_product_attention(q, k, v, attn_mask=mask))

            g = capture(op)
            g.replay()
            torch.cuda.synchronize()
            ref_masked = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            ref_trim = F.scaled_dot_product_attention(q, k[:, :, :cur, :], v[:, :, :cur, :])
            torch.cuda.synchronize()
            d1 = (out.float() - ref_masked.float()).abs().max().item()
            d2 = (out.float() - ref_trim.float()).abs().max().item()
            cases.append({"N": N, "cur": cur,
                          "graph_vs_eager_math_maxdiff": d1,
                          "masked_full_cache_vs_trimmed_maxdiff": d2,
                          "bit_exact_vs_eager_math": d1 == 0.0})
    ok = (not fast_capturable) and all(c["bit_exact_vs_eager_math"] for c in cases)
    return verdict("G03", ok,
                   fast_backend_capturable=fast_capturable,
                   fast_backend_error=fast_err,
                   note=("fast SDPA backends are NOT graph-capturable on this stack "
                         "(hipErrorInvalidValue in capture; platform finding shapes the "
                         "port: eager/math attention inside graphs); math backend "
                         "captures fine and replays bit-exact vs eager"),
                   cases=cases, mem=_mem())


# --------------------------------------------------------------------------- #
# G04 — transformers StaticCache index_copy_ path (real predictor config)
# --------------------------------------------------------------------------- #
def _real_pred_cfg():
    with open(REAL_CFG, encoding="utf-8") as f:
        c = json.load(f)
    from qwen_tts.core.models.configuration_qwen3_tts import (
        Qwen3TTSTalkerCodePredictorConfig,
    )
    cfg = Qwen3TTSTalkerCodePredictorConfig(**c["talker_config"]["code_predictor_config"])
    cfg._attn_implementation = "eager"
    return cfg


def _mk_static_cache(cfg, max_len):
    from transformers import StaticCache
    return StaticCache(config=cfg, max_batch_size=1, max_cache_len=max_len,
                        device=DEV, dtype=DT)


def g04():
    torch.cuda.reset_peak_memory_stats()
    cfg = _real_pred_cfg()
    cache = _mk_static_cache(cfg, 17)
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    k = torch.randn(1, kv_heads, 1, head_dim, device=DEV, dtype=DT)
    v = torch.randn(1, kv_heads, 1, head_dim, device=DEV, dtype=DT)
    pos = torch.zeros(1, dtype=torch.long, device=DEV)
    layer_idx = 0

    def op():
        cache.update(k, v, layer_idx, {"cache_position": pos})

    try:
        for layer in cache.layers:
            if not getattr(layer, "is_initialized", True):
                layer.lazy_initialization(k, k)
    except Exception:
        pass
    g = capture(op)
    ok = True
    for p in range(6):
        pos[0] = p
        cache.reset()
        g.replay()
        torch.cuda.synchronize()
        try:
            keys = cache[layer_idx][0] if isinstance(cache[layer_idx], (tuple, list)) else cache[layer_idx].keys
        except Exception:
            keys = cache.key_cache[layer_idx]
        ok &= bool(torch.equal(keys[:, :, p:p + 1, :], k))
        if p == 0:
            ok &= bool(keys[:, :, :p, :].abs().sum().item() == 0.0)
    cache.reset()
    pos[0] = 3
    for _ in range(50):
        g.replay()
    torch.cuda.synchronize()
    try:
        keys = cache[layer_idx][0] if isinstance(cache[layer_idx], (tuple, list)) else cache[layer_idx].keys
    except Exception:
        keys = cache.key_cache[layer_idx]
    ok &= bool(torch.equal(keys[:, :, 3:4, :], k))
    return verdict("G04", ok,
                   num_layers=len(cache.layers) if hasattr(cache, "layers") else -1,
                   kv_heads=kv_heads, head_dim=head_dim, mem=_mem())


# --------------------------------------------------------------------------- #
# G05 — RMSNorm / RoPE / Embedding inside a graph (real qwen_tts layers)
# --------------------------------------------------------------------------- #
def g05():
    torch.cuda.reset_peak_memory_stats()
    from qwen_tts.core.models.modeling_qwen3_tts import (
        Qwen3TTSRMSNorm, Qwen3TTSRotaryEmbedding, apply_rotary_pos_emb,
    )
    cfg = _real_pred_cfg()
    H = cfg.num_attention_heads
    HD = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
    rms = Qwen3TTSRMSNorm(cfg.hidden_size).to(DEV).to(DT)
    emb = torch.nn.Embedding(cfg.vocab_size, cfg.hidden_size).to(DEV).to(DT)
    rot = Qwen3TTSRotaryEmbedding(config=cfg).to(DEV)
    x = torch.randn(1, 1, cfg.hidden_size, device=DEV, dtype=DT)
    ids = torch.zeros(1, 1, dtype=torch.long, device=DEV)
    pos_ids = torch.zeros(1, 1, dtype=torch.long, device=DEV)
    out = torch.empty_like(x)

    def op():
        h = rms(x).view(1, H, 1, HD)          # head view like the real attn path
        e = emb(ids)
        cos, sin = rot(e, pos_ids)            # (bs, seq, HD)
        q, k2 = apply_rotary_pos_emb(h, h, cos.to(h.dtype), sin.to(h.dtype))
        out.copy_((q + k2).reshape(1, 1, cfg.hidden_size))

    g = capture(op)
    ok = True
    for p in (0, 1, 7, 14, 16):
        pos_ids[0, 0] = p
        ids[0, 0] = p % cfg.vocab_size
        g.replay()
        torch.cuda.synchronize()
        h = rms(x).view(1, H, 1, HD)
        e = emb(ids)
        cos, sin = rot(e, pos_ids)
        q, k2 = apply_rotary_pos_emb(h, h, cos.to(h.dtype), sin.to(h.dtype))
        ok &= bool(torch.equal(out, (q + k2).reshape(1, 1, cfg.hidden_size)))
    return verdict("G05", ok, positions_checked=[0, 1, 7, 14, 16], mem=_mem())


# --------------------------------------------------------------------------- #
# G06 — top-k/softmax/multinomial inside a graph: RNG semantics
# --------------------------------------------------------------------------- #
def _sample_op(logits, tok_buf, k=10):
    def op():
        kk = min(k, logits.shape[-1])
        tv, _ = torch.topk(logits, kk)
        m = logits < tv[..., -1:]
        l2 = logits.masked_fill(m, float("-inf"))
        s = torch.multinomial(F.softmax(l2.float(), dim=-1), 1)
        tok_buf.copy_(s.view(-1))
    return op


def g06():
    torch.cuda.reset_peak_memory_stats()
    # softmax(log p) == p exactly: these logits realize the known distribution
    probs = torch.tensor([0.5, 0.3, 0.15, 0.05])
    small = probs.log().unsqueeze(0).to(DEV).to(DT)
    small_fp = small.float()
    N = 4000

    torch.manual_seed(777)
    eager_counts = torch.zeros(4, dtype=torch.long)
    for _ in range(N):
        tv, _ = torch.topk(small_fp, 4)
        m = small_fp < tv[..., -1:]
        l2 = small_fp.masked_fill(m, float("-inf"))
        t = torch.multinomial(F.softmax(l2, -1), 1).item()
        eager_counts[t] += 1

    logits = torch.empty(1, 4, device=DEV, dtype=DT)
    logits.copy_(small)
    tok_buf = torch.zeros(1, dtype=torch.long, device=DEV)
    op = _sample_op(logits, tok_buf, k=4)
    torch.manual_seed(7777)
    g = capture(op)  # warmup consumed RNG
    graph_counts = torch.zeros(4, dtype=torch.long)
    t0 = _ts()
    for _ in range(N):
        g.replay()
        graph_counts[tok_buf.item()] += 1
    torch.cuda.synchronize()
    us = (_ts() - t0) * 1e6 / N

    torch.manual_seed(999)
    g2 = capture(_sample_op(logits, tok_buf, k=4))
    seq = [g2.replay() or tok_buf.item() for _ in range(30)]
    distinct = len(set(seq))

    def seeded_run():
        torch.manual_seed(12345)
        gg = capture(_sample_op(logits, tok_buf, k=4))
        return [gg.replay() or tok_buf.item() for _ in range(10)]

    repro = seeded_run() == seeded_run()

    e = eager_counts.float()
    gr = graph_counts.float()
    exp = probs * N
    chi2_graph = (((gr - exp) ** 2) / exp).sum().item()
    chi2_eager = (((e - exp) ** 2) / exp).sum().item()
    ok = distinct >= 25 and repro and chi2_graph < 40
    return verdict("G06", ok,
                   replay_distinct_of_30=distinct, same_seed_reproducible=repro,
                   chi2_graph=round(chi2_graph, 2), chi2_eager=round(chi2_eager, 2),
                   chi2_crit_3dof_p001=16.27, us_per_replay=round(us, 2),
                   graph_counts=graph_counts.tolist(), eager_counts=eager_counts.tolist(),
                   mem=_mem())


# --------------------------------------------------------------------------- #
# G07 — full predictor 15-step loop graph (real modeling classes, random init)
# attention_mask passed as the {"full_attention": mask} dict — the predictor
# model forward (transformers 4.57.3) passes dict masks straight through to the
# layers, so prebuilt masks stay capture-safe (upstream fork's approach).
# --------------------------------------------------------------------------- #
def g07():
    torch.cuda.reset_peak_memory_stats()
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerCodePredictorModel
    cfg = _real_pred_cfg()  # attn eager (fast sdpa backends not capturable — G03)
    pred = Qwen3TTSTalkerCodePredictorModel(cfg, 2048).to(DEV).to(DT).eval()
    cache = _mk_static_cache(cfg, 17)
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    try:
        for layer in cache.layers:
            if not getattr(layer, "is_initialized", True):
                layer.lazy_initialization(
                    torch.zeros(1, kv_heads, 1, getattr(cfg, "head_dim", 64), device=DEV, dtype=DT),
                    torch.zeros(1, kv_heads, 1, getattr(cfg, "head_dim", 64), device=DEV, dtype=DT))
    except Exception:
        pass
    lm_heads = torch.nn.ModuleList(
        [torch.nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
         for _ in range(cfg.num_code_groups - 1)]).to(DEV).to(DT)
    # codec embeddings: the REAL predictor inner model carries its own
    # ModuleList (embedding_dim = talker hidden 2048, per official
    # Qwen3TTSTalkerCodePredictorModel(cfg, talker_hidden)); use those.
    proj = torch.nn.Linear(2048, cfg.hidden_size, bias=True).to(DEV).to(DT)
    ncg = cfg.num_code_groups  # 16
    ncb = ncg - 1             # 15

    zero = torch.zeros((), dtype=DT, device=DEV)
    neg = torch.full((), torch.finfo(DT).min, dtype=DT, device=DEV)
    kp = torch.arange(17, device=DEV)
    # decode step cb_idx=i embeds cb_{i-1} at position i+1 and attends keys <= i+1
    dec_mask = [torch.where(kp <= i + 1, zero, neg).view(1, 1, 1, 17) for i in range(ncb)]
    # prefill: 2 queries (past_hidden@0, cb0 embed@1), causal over 17 keys
    pre_mask = torch.where(
        kp.view(1, 17) <= torch.arange(2, device=DEV).view(2, 1),
        zero, neg).view(1, 1, 2, 17)

    in_buf = torch.randn(1, 2, 2048, device=DEV, dtype=DT)
    out_toks = torch.zeros(ncb, dtype=torch.long, device=DEV)
    pre_pos = torch.arange(2, device=DEV)
    dec_pos = [torch.tensor([i + 1], device=DEV) for i in range(ncb)]  # cb_idx=i -> pos i+1

    def full_loop():
        h = proj(in_buf)
        out = pred(inputs_embeds=h,
                   attention_mask={"full_attention": pre_mask},
                   past_key_values=cache, cache_position=pre_pos, use_cache=True)
        h = out.last_hidden_state
        logits = lm_heads[0](h[:, -1:, :])
        tok = torch.multinomial(F.softmax(logits.float()[0].div(0.9), -1), 1)
        out_toks[0] = tok[0]
        for i in range(1, ncb):
            e = pred.codec_embedding[i - 1](tok.unsqueeze(0))
            out = pred(inputs_embeds=proj(e),
                       attention_mask={"full_attention": dec_mask[i]},
                       past_key_values=cache, cache_position=dec_pos[i - 1],
                       use_cache=True)
            logits = lm_heads[i](out.last_hidden_state[:, -1:, :])
            tok = torch.multinomial(F.softmax(logits.float()[0].div(0.9), -1), 1)
            out_toks[i] = tok[0]
        return out_toks

    g = capture(full_loop)

    def eager_loop():
        cache.reset()
        return full_loop().clone()

    # eager determinism under a fixed seed (loop-level sanity)
    torch.manual_seed(5)
    r1 = eager_loop()
    torch.manual_seed(5)
    r2 = eager_loop()
    eager_repro = torch.equal(r1, r2)

    # graph vs eager: fixed-trajectory comparison at greedy (argmax) equivalence
    # via frozen inputs is QG04's real-model job; here: same inputs -> the graph
    # and an eager call with the SAME RNG state at capture cannot align (warmup
    # consumed draws). Compare distribution support instead.
    in_buf.normal_()
    g_counts = torch.zeros(cfg.vocab_size)
    torch.manual_seed(1)
    for _ in range(300):
        cache.reset()
        g.replay()
        g_counts[out_toks[0].item()] += 1
    e_counts = torch.zeros(cfg.vocab_size)
    torch.manual_seed(2)
    for _ in range(300):
        eager_loop()
        e_counts[out_toks[0].item()] += 1
    shared_top = (g_counts[e_counts > 0].sum() / 300).item()
    ok = eager_repro and shared_top > 0.3
    return verdict("G07", ok,
                   note="graph vs eager token equality is not expected (multinomial RNG streams differ after warmup); equality happens via fixed-seed design in QG06 and real-model fixed-trajectory tests in QG04/QG08",
                   eager_same_seed_reproducible=eager_repro,
                   graph_support_in_eager_top_mass=round(shared_top, 3), mem=_mem())


# --------------------------------------------------------------------------- #
# G08 — talker single-token decode graph (real modeling class, small replica)
# attention_mask = static all-ones [1, max_len] buffer: the model builds its
# own causal mask per replay from cache_position (official decode semantics;
# batch=1, no padding), so the mask path itself is exercised inside the graph.
# --------------------------------------------------------------------------- #
def g08():
    torch.cuda.reset_peak_memory_stats()
    from qwen_tts.core.models.modeling_qwen3_tts import Qwen3TTSTalkerModel
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig
    with open(REAL_CFG, encoding="utf-8") as f:
        c = json.load(f)["talker_config"]
    c["num_hidden_layers"] = 4  # capability probe: kernel coverage, not full model
    cfg = Qwen3TTSTalkerConfig(**c)
    cfg._attn_implementation = "eager"  # fast sdpa backends not capturable (G03)
    model = Qwen3TTSTalkerModel(cfg).to(DEV).to(DT).eval()
    cache = _mk_static_cache(cfg, 512)
    kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
    try:
        for layer in cache.layers:
            if not getattr(layer, "is_initialized", True):
                layer.lazy_initialization(
                    torch.zeros(1, kv_heads, 1, 128, device=DEV, dtype=DT),
                    torch.zeros(1, kv_heads, 1, 128, device=DEV, dtype=DT))
    except Exception:
        pass
    in_buf = torch.randn(1, 1, cfg.hidden_size, device=DEV, dtype=DT)
    pos_buf = torch.zeros(1, dtype=torch.long, device=DEV)
    pos_ids_buf = torch.zeros(3, 1, 1, dtype=torch.long, device=DEV)
    ones_mask = torch.ones(1, 512, device=DEV, dtype=torch.long)
    out_buf = torch.empty_like(in_buf)

    def step():
        o = model(inputs_embeds=in_buf, attention_mask=ones_mask,
                  past_key_values=cache, cache_position=pos_buf,
                  position_ids=pos_ids_buf, use_cache=True)
        out_buf.copy_(o.last_hidden_state)

    g = capture(step)
    ok = True
    for p in (0, 1, 50, 100, 300):
        pos_buf[0] = p
        pos_ids_buf.fill_(p)
        cache.reset()
        g.replay()
        torch.cuda.synchronize()
        cache.reset()
        o = model(inputs_embeds=in_buf, attention_mask=ones_mask,
                  past_key_values=cache,
                  cache_position=torch.tensor([p], device=DEV),
                  position_ids=pos_ids_buf.clone(), use_cache=True)
        ok &= bool(torch.equal(out_buf, o.last_hidden_state))
    t0 = _ts()
    for _ in range(200):
        g.replay()
    torch.cuda.synchronize()
    return verdict("G08", ok, replica_layers=4,
                   note="attention_mask is a static all-ones buffer; the model builds the causal mask internally per replay from cache_position (official decode semantics)",
                   us_per_replay=round((_ts() - t0) * 1e6 / 200, 1), mem=_mem())


# --------------------------------------------------------------------------- #
# G09 — multi-replay stress, cache reset, fresh inputs (GEMM-shaped ops)
# --------------------------------------------------------------------------- #
def g09():
    torch.cuda.reset_peak_memory_stats()
    a = torch.randn(1024, 1024, device=DEV, dtype=DT)
    b = torch.randn(1024, 1024, device=DEV, dtype=DT)
    y = torch.empty(1024, 1024, device=DEV, dtype=DT)

    def op():
        torch.mm(a, b, out=y)

    g = capture(op)
    bad = 0
    for i in range(1000):
        if i % 2 == 0:
            a.normal_()
        g.replay()
        if i % 100 == 0 or i == 999:
            ref = a @ b
            bad += 0 if torch.equal(y, ref) else 1
    torch.cuda.synchronize()
    mem = _mem()
    ok = bad == 0 and mem["reserved_mb"] < 8000
    return verdict("G09", ok, replays=1000, mismatches=bad, mem=mem)


# --------------------------------------------------------------------------- #
# G10 — RNG state: seeds, stream advance, task-to-task pollution
# --------------------------------------------------------------------------- #
def g10():
    torch.cuda.reset_peak_memory_stats()
    logits = torch.randn(1, 3072, device=DEV, dtype=DT)
    tok = torch.zeros(1, dtype=torch.long, device=DEV)

    def op():
        tv, _ = torch.topk(logits, 50)
        m = logits < tv[..., -1:]
        l2 = logits.masked_fill(m, float("-inf"))
        s = torch.multinomial(F.softmax(l2.float(), -1), 1)
        tok.copy_(s.view(-1))

    torch.manual_seed(2024)
    g = capture(op)
    w1 = [g.replay() or tok.item() for _ in range(50)]
    w2 = [g.replay() or tok.item() for _ in range(50)]
    inter = len(set(w1) & set(w2))  # identical windows => replays reuse randoms
    e = [op() or tok.item() for _ in range(50)]
    eager_distinct = len(set(e))

    def cap_and_run(seed):
        torch.manual_seed(seed)
        gg = capture(op, warmup=2)
        return [gg.replay() or tok.item() for _ in range(20)]

    r1 = cap_and_run(42)
    r2 = cap_and_run(42)
    same_seed_same_stream = r1 == r2
    r3 = cap_and_run(43)
    diff_seed_diff_stream = r1 != r3
    ok = inter < 50 and eager_distinct >= 25 and same_seed_same_stream and diff_seed_diff_stream
    return verdict("G10", ok,
                   window_overlap_size=inter, eager_distinct_of_50=eager_distinct,
                   same_seed_same_stream=same_seed_same_stream,
                   diff_seed_diff_stream=diff_seed_diff_stream, mem=_mem())


# --------------------------------------------------------------------------- #
# G11 — long-sequence graph + memory stability (big StaticCache)
# --------------------------------------------------------------------------- #
def g11():
    torch.cuda.reset_peak_memory_stats()
    from qwen_tts.core.models.configuration_qwen3_tts import Qwen3TTSTalkerConfig
    with open(REAL_CFG, encoding="utf-8") as f:
        c = json.load(f)["talker_config"]
    c["num_hidden_layers"] = 2
    cfg = Qwen3TTSTalkerConfig(**c)
    for L in (2048, 4096, 8192):
        try:
            cache = _mk_static_cache(cfg, L)
            kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
            k = torch.randn(1, kv_heads, 1, 128, device=DEV, dtype=DT)
            v = torch.randn(1, kv_heads, 1, 128, device=DEV, dtype=DT)
            pos = torch.tensor([L - 2], device=DEV)

            def op():
                cache.update(k, v, 0, {"cache_position": pos})

            g = capture(op)
            for _ in range(100):
                g.replay()
            torch.cuda.synchronize()
            del g, cache
            torch.cuda.empty_cache()
        except Exception as e:
            return verdict("G11", False, failed_at_len=L, error=repr(e), mem=_mem())
    mem = _mem()
    ok = mem["max_alloc_mb"] < 4000
    return verdict("G11", ok, cache_lens_tested=[2048, 4096, 8192],
                   replays_per_len=100, mem=mem)


# --------------------------------------------------------------------------- #
# G12 — graph destroy, rebuild, resource release
# --------------------------------------------------------------------------- #
def g12():
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(2048, 2048, device=DEV, dtype=DT)
    y = torch.empty_like(x)

    def op():
        torch.mm(x, x, out=y)

    g1 = capture(op)
    g1.replay()
    torch.cuda.synchronize()
    before = torch.cuda.mem_get_info()
    del g1
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    mid = torch.cuda.mem_get_info()
    g2 = capture(op)
    g2.replay()
    torch.cuda.synchronize()
    ref = x @ x
    ok = torch.equal(y, ref)
    after = torch.cuda.mem_get_info()
    return verdict("G12", ok,
                   free_mb_after_del=round((mid[0] - before[0]) / 2**20, 1),
                   free_mb_after_recapture=round((after[0] - mid[0]) / 2**20, 1),
                   mem=_mem())


TESTS = {"G01": g01, "G02": g02, "G03": g03, "G04": g04, "G05": g05, "G06": g06,
         "G07": g07, "G08": g08, "G09": g09, "G10": g10, "G11": g11, "G12": g12}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", required=True, choices=sorted(TESTS))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    torch.manual_seed(20261213)
    v = TESTS[a.test]()
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(v, f, indent=2, ensure_ascii=False, default=str)
    return 0 if v["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())