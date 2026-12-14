"""Time the isolated 28 attention calls and check an alternative grouped layout."""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from bench_860m_gemv import measure
from qtt_runtime.gfx1152_f4 import AlignedStep


def aligned(r, q, k, v, mask):
    return AlignedStep.aligned(r, None, q, k, v, attention_mask=mask, scaling=128**-0.5)[0]


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(5701)
    rows = []
    for cap, n in ((255, 191), (512, 269), (512, 448), (1024, 741)):
        kp = torch.arange(cap, device="cuda")
        r = SimpleNamespace(cap=cap, kp=kp, ctrl=kp[:2] * 0 + n - 1, grouped=False)
        AlignedStep.layout(r)
        q = torch.randn((28, 1, 16, 1, 128), device="cuda", dtype=torch.bfloat16)
        k = torch.randn((28, 1, 8, cap, 128), device="cuda", dtype=q.dtype)
        v = torch.randn_like(k)
        mask = q.new_zeros(1, 1, 1, cap)
        mask[..., n:] = torch.finfo(q.dtype).min
        inputs = [(r, a, b, c, mask) for a, b, c in zip(q, k, v, strict=True)]
        ref, us, _ = measure(lambda inputs=inputs: [aligned(*x) for x in inputs], 1, 0)
        r.grouped = True
        other, trial, _ = measure(lambda inputs=inputs: [aligned(*x) for x in inputs], 1, 0)
        diff = sum((a != b).sum() for a, b in zip(ref, other, strict=True)).item()
        rows.append(
            {
                "cap": cap,
                "valid": n,
                "layers": 28,
                "aligned_us": us,
                "grouped_us": trial,
                "grouped_diff": diff,
            }
        )
        print(rows[-1], flush=True)
    args.out.write_text(json.dumps(rows, indent=2) + "\n", "utf8")
    if any(row["grouped_diff"] for row in rows):
        raise RuntimeError("grouped attention changed the output")


if __name__ == "__main__":
    run()
