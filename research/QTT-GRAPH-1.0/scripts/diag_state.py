#!/usr/bin/env python
"""diag_state.py — which leftover makes full_graph+GQA depend on the previous request,
and do the fused and the predictor-only graphs draw the same in-graph random numbers?

Output: research/QTT-GRAPH-1.0/evidence/r3/state_diag.json
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, PredictorRunner, TalkerStepRunner, hard_exit, ensure_runnable_attention  # noqa: E402
from verify_graph import generate  # noqa: E402

FRAMES, SEED = 24, 101


def same(a, b):
    return bool(a.shape == b.shape and torch.equal(a, b))


def first_div(a, b):
    n = min(a.shape[0], b.shape[0])
    return next((i for i in range(n) if not torch.equal(a[i], b[i])), None) if n else 0


def zero(rt, what):
    for r in rt._runners.values():
        if "kv" in what:
            for l in r.cache.layers:
                l.keys.zero_(); l.values.zero_()
        if "out" in what:
            r.trail.zero_(); r.codes.zero_(); r.hid.zero_(); r.hidden.zero_(); r.seq_in.zero_()
        if "pc" in what and r._pcache is not None:
            for l in r._pcache.layers:
                l.keys = torch.empty(0, device=l.keys.device, dtype=l.keys.dtype)
                l.values = torch.empty(0, device=l.values.device, dtype=l.values.dtype)
        if "pr" in what and r.pred is not None:
            r.pred.in_buf.zero_(); r.pred.logits_buf.zero_(); r.pred.forced_buf.zero_(); r.pred.out_buf.zero_()


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    import bench_b0 as b0
    text, _ = b0.spoken_text(b0.ASSETS["texts"]["casting_short_vd"]["display_text"])
    instruct = b0.ASSETS["voice_description_v4_0"]

    def g():
        return generate(tts, text=text, instruct=instruct, max_new_tokens=FRAMES, seed=SEED)[0]

    # ---------------- X3: in-graph draws, predictor-only vs fused ----------------
    GEN = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9,
               output_hidden_states=True, return_dict_in_generate=True)
    pr = PredictorRunner(tk.code_predictor, GEN)
    pr.build(False)
    rn = TalkerStepRunner(tk, 512, pr, attn="official").build(False)
    # the fused step feeds the predictor cat(talker hidden, TALKER codec_embedding(token)) (official decode branch)
    x = torch.randn(1, 2, 2048, device="cuda", dtype=torch.bfloat16)
    x[:, 1:] = tk.get_input_embeddings()(torch.tensor([[100]], device="cuda"))

    def bind():
        rn.hidden.copy_(x[:, :1]); rn.ctrl[0] = 100; rn.ctrl[1] = 264; rn.l0.fill_(264); rn.t_max.fill_(1)

    def draws(replay, n=12):
        out = []
        for _ in range(n):
            torch.manual_seed(5)
            replay()
            out.append((pr.out_buf.clone(), torch.rand(4, device="cuda")))
        return out

    h1 = draws(lambda: pr.replay(x))
    bind()

    def fused():
        bind()
        rn.graph.replay()
    h3 = draws(fused)
    res["X3_first_draw_equal"] = [bool(torch.equal(h1[i][0], h3[i][0])) for i in range(3)]
    res["X3_post_rng_equal"] = [bool(torch.equal(h1[i][1], h3[i][1])) for i in range(3)]
    res["X3_h1_reproducible"] = bool(torch.equal(h1[0][0], h1[1][0]))
    res["X3_h3_reproducible"] = bool(torch.equal(h3[0][0], h3[1][0]))
    res["X3_h1_tokens"] = h1[0][0].tolist(); res["X3_h3_tokens"] = h3[0][0].tolist()
    res["X3_h1_post"] = h1[0][1].tolist(); res["X3_h3_post"] = h3[0][1].tolist()
    # eager reference for the same seed
    torch.manual_seed(5)
    eager = pr.run_eager(x)
    res["X3_eager_tokens"] = eager[0].tolist()
    torch.manual_seed(5)
    e = pr.run_eager(x); post_e = torch.rand(4, device="cuda")
    res["X3_eager_post"] = post_e.tolist()
    torch.manual_seed(5)
    bind(); rn.step(); post_f = torch.rand(4, device="cuda")
    res["X3_fused_eager_step_tokens"] = pr.out_buf.tolist(); res["X3_fused_eager_post"] = post_f.tolist()
    res["X3_h1_vs_eager_equal"] = bool(torch.equal(h1[0][0], e[0].cpu() if e[0].is_cpu else e[0]))
    res["X3_h3_vs_eager_equal"] = bool(torch.equal(h3[0][0], e[0]))
    print("X3", json.dumps({k: v for k, v in res.items() if k.startswith("X3")}), flush=True)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "state_diag.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
