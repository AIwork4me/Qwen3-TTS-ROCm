#!/usr/bin/env python
"""diag_rng_base.py — in-graph multinomial == eager multinomial for which generator states?
The fused/predictor graphs matched eager draws when the replay started right after
torch.manual_seed (offset 0). In a real generation the first replay starts after the talker's
own eager multinomial. Sweep the generator state before the replay.

Output: research/QTT-GRAPH-1.0/evidence/r3/rng_base_diag.json
"""
from __future__ import annotations

import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
MISSION = os.path.join(REPO, "research", "QTT-GRAPH-1.0")
sys.path.insert(0, MISSION)
os.environ.setdefault("QWEN3_TTS_ROCM_MODELS_DIR", os.path.join(REPO, "models"))
os.environ.setdefault("QWEN3_TTS_ROCM_QUIET", "1")
import torch  # noqa: E402

from qwen3_tts_rocm import loader  # noqa: E402
from qtt import GraphRuntime, PredictorRunner, TalkerStepRunner, hard_exit, ensure_runnable_attention  # noqa: E402

GEN = dict(max_new_tokens=15, do_sample=True, top_p=1.0, top_k=50, temperature=0.9,
           output_hidden_states=True, return_dict_in_generate=True)


def main() -> int:
    res = {"platform": ensure_runnable_attention()}
    tts = loader.load("voice-design")
    tk = tts.model.talker
    pr = PredictorRunner(tk.code_predictor, GEN)
    pr.build(False)
    rn = TalkerStepRunner(tk, 512, pr, attn="official").build(False)
    x = torch.randn(1, 2, 2048, device="cuda", dtype=torch.bfloat16)
    x[:, 1:] = tk.get_input_embeddings()(torch.tensor([[100]], device="cuda"))

    def bind():
        rn.hidden.copy_(x[:, :1]); rn.ctrl[0] = 100; rn.ctrl[1] = 264; rn.l0.fill_(264); rn.t_max.fill_(1)

    talker_probs = torch.softmax(torch.randn(1, 3072, device="cuda"), -1)
    prefixes = {
        "offset0": lambda: None,
        "talker_multinomial_1": lambda: torch.multinomial(talker_probs, 1),
        "talker_multinomial_2": lambda: (torch.multinomial(talker_probs, 1), torch.multinomial(talker_probs, 1)),
        "rand1": lambda: torch.rand(1, device="cuda"),
        "rand5": lambda: torch.rand(5, device="cuda"),
        "rand100000": lambda: torch.rand(100000, device="cuda"),
        "pred_multinomial_2048": lambda: torch.multinomial(torch.softmax(torch.randn(1, 2048, device="cuda"), -1), 1),
    }
    for name, pre in prefixes.items():
        row = {}
        torch.manual_seed(9)
        pre()
        eager = pr.run_eager(x)[0].clone()
        torch.manual_seed(9)
        pre()
        h1 = pr.replay(x)[0].clone()
        torch.manual_seed(9)
        pre()
        bind(); rn.graph.replay(); h3 = pr.out_buf.clone()
        row = {"h1_eq_eager": bool(torch.equal(h1, eager)), "h3_eq_eager": bool(torch.equal(h3, eager)),
               "h1_eq_h3": bool(torch.equal(h1, h3)), "equal_positions": int((eager[0] == h1).sum())}
        res[name] = row
        print(name, json.dumps(row), flush=True)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "rng_base_diag.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
