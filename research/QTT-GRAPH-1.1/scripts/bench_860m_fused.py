"""Measure the checked capture substitutions independently on the pinned stack."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from bench_860m_gemv import measure
from qtt_runtime import fused_860m as fused
from qtt_runtime.gfx1152_f4 import AlignedStep
from qwen_tts.core.models import modeling_qwen3_tts as model


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(455)
    rows = []

    def compare(label, inputs, old, new):
        ref, ta, _ = measure(lambda: [old(*x) for x in inputs], len(inputs), 0)
        out, tb, _ = measure(lambda: [new(*x) for x in inputs], len(inputs), 0)
        diff = sum(
            (a != b).sum() for lhs, rhs in zip(ref, out, strict=True) for a, b in zip(lhs, rhs, strict=True)
        ).item()
        row = {"operation": label, "calls": len(inputs), "stock_us": ta, "fused_us": tb, "diff": diff}
        rows.append(row)
        print(row, flush=True)
        args.out.write_text(json.dumps(rows, indent=2) + "\n", "utf8")
        if diff:
            raise RuntimeError(row)

    def rnd(*shape):
        return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

    for n, width in [(128, 8), (128, 16), (128, 32), (1024, 1), (1024, 2), (2048, 1)]:

        def orig(x, w):
            f = x.float()
            return ((f * torch.rsqrt(f.square().mean(-1, keepdim=True) + 1.0e-6)).bfloat16() * w,)

        compare(
            f"rms-{n}x{width}",
            [(x, w) for x, w in zip(rnd(128, width, n), rnd(128, n), strict=True)],
            orig,
            lambda x, w: (fused.norm(x, w),),
        )
    for multi in [0, 1]:
        inputs = [
            (
                rnd(1, 16, 1, 128),
                rnd(1, 8, 1, 128),
                rnd(3 if multi else 1, 1, 1, 128),
                rnd(3 if multi else 1, 1, 1, 128),
            )
            for _ in range(100)
        ]

        def rot(q, k, c, s, multi=multi):
            if multi:
                return model.apply_multimodal_rotary_pos_emb(q, k, c, s, [24, 20, 20], True)
            return model.apply_rotary_pos_emb(q, k, c[0], s[0])

        compare(f"rope-{multi}", inputs, rot, lambda *inp, multi=multi: fused.rotate(*inp, multi))
    for cap, n in [(255, 191), (512, 269), (512, 448), (1024, 741)]:
        kp = torch.arange(cap, device="cuda")
        r = SimpleNamespace(cap=cap, kp=kp, ctrl=kp[:2] * 0 + n - 1, grouped=True)
        AlignedStep.layout(r)
        mask = torch.zeros(1, 1, 1, cap, dtype=torch.bfloat16, device="cuda")
        mask[..., n:] = torch.finfo(torch.bfloat16).min
        inputs = [
            (r, None, rnd(1, 16, 1, 128), rnd(1, 8, cap, 128), rnd(1, 8, cap, 128), mask, 128**-0.5)
            for _ in range(28)
        ]
        compare(
            f"attn-{cap}/{n}",
            inputs,
            lambda *x: AlignedStep.aligned(*x)[:1],
            lambda *x: fused.aligned(*x)[:1],
        )


if __name__ == "__main__":
    main()
