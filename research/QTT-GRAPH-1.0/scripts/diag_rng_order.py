#!/usr/bin/env python
"""diag_rng_order.py — does capturing another graph AFTER an RNG-bearing graph change that
graph's replay (RNG base)? And does the reverse order? Pure ops, no model.

A = graph containing 15 multinomial draws (like the predictor frame)
S = graph without RNG (like the talker step)
reference = the same 15 eager draws from the same generator state

Output: research/QTT-GRAPH-1.0/evidence/r3/rng_order_diag.json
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

from qtt import hard_exit  # noqa: E402
from qtt.core import capture_graph  # noqa: E402

DEV = "cuda"
res = {}


def draws15(buf=None, probs=None, talker=None):
    out = []
    for _ in range(15):
        t = torch.multinomial(probs, 1)
        out.append(t)
    if talker is not None:
        out.append(torch.multinomial(talker, 1))
    return out


def main() -> int:
    torch.manual_seed(0)
    probs = torch.softmax(torch.randn(1, 2048, device=DEV) * 3, -1)
    talker = torch.softmax(torch.randn(1, 3072, device=DEV) * 3, -1)
    acc = torch.zeros(16, dtype=torch.long, device=DEV)

    def frame():
        for s in range(15):
            acc[s] = torch.multinomial(probs, 1)[0]
        acc[15] = torch.multinomial(talker, 1)[0]          # the talker's own draw right after

    x = torch.randn(64, device=DEV)
    y = torch.zeros(64, device=DEV)

    def step():
        y.copy_(x * 2.0 + 1.0)

    def eager_ref():
        o = []
        for s in range(15):
            o.append(int(torch.multinomial(probs, 1)[0]))
        o.append(int(torch.multinomial(talker, 1)[0]))
        return o

    def trial(A, S, name, pre=lambda: None):
        torch.manual_seed(9)
        pre()
        ref = eager_ref()
        out = {}
        for tag, fn in (("A_then_S", lambda: (A.replay(), S.replay())), ("S_then_A", lambda: (S.replay(), A.replay())),
                        ("A_only", lambda: A.replay())):
            torch.manual_seed(9)
            pre()
            fn()
            torch.cuda.synchronize()
            out[tag] = {"equal_eager": acc.tolist() == ref, "match": int((acc.cpu() == torch.tensor(ref)).sum())}
        res[name] = out
        print(name, json.dumps(out), flush=True)

    # order 1: A captured first, then S
    A1 = capture_graph(frame, warmup=1)
    S1 = capture_graph(step, warmup=1)
    trial(A1, S1, "captured_A_then_S")
    # order 2: S first, then A
    S2 = capture_graph(step, warmup=1)
    A2 = capture_graph(frame, warmup=1)
    trial(A2, S2, "captured_S_then_A")
    # control: A with no second graph at all
    A3 = capture_graph(frame, warmup=1)
    trial(A3, S1, "control_A_single_graph_vs_S1_never_replayed")
    # with a token0 draw before (as in the real loop: talker multinomial, then the frame)
    tok0 = talker
    A4 = capture_graph(frame, warmup=1)
    S4 = capture_graph(step, warmup=1)

    def pre_tok():
        torch.multinomial(tok0, 1)
    trial(A4, S4, "with_token0_draw_before_A_then_S", pre_tok)
    A5 = capture_graph(frame, warmup=1)
    trial(A5, S4, "with_token0_draw_before_A_single", pre_tok)
    json.dump(res, open(os.path.join(MISSION, "evidence", "r3", "rng_order_diag.json"), "w", encoding="utf-8"), indent=1)
    return 0


if __name__ == "__main__":
    hard_exit(main())
