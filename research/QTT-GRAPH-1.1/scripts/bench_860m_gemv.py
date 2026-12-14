"""Matrix-vector diagnostic. Times and mismatches are specific to this ROCm stack."""

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from qtt_runtime.gemv_860m import fast

# Output features, input features. These are the dimensions of the recurrent
# linear layers and heads in the pinned 1.7B model.
SHAPES = [
    (2048, 2048),
    (1024, 2048),
    (6144, 2048),
    (2048, 6144),
    (2048, 1024),
    (1024, 1024),
    (3072, 1024),
    (1024, 3072),
    (3072, 2048),
]


def measure(fn, ops, traffic):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            result = fn()
    torch.cuda.synchronize()
    g.replay()
    torch.cuda.synchronize()
    start = time.perf_counter()
    for _ in range(12):
        g.replay()
    torch.cuda.synchronize()
    elapsed = (time.perf_counter() - start) / 12
    return result, round(elapsed * 1e6 / ops, 2), round(traffic / elapsed / 1e9, 2)


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(1758)
    rows = []
    for n, k in SHAPES:
        count = min(48, max(6, 64 * 1024 * 1024 // (n * k)))
        mats = torch.randn((count, n, k), dtype=torch.bfloat16, device="cuda")
        x = torch.randn((count, 1, k), dtype=torch.bfloat16, device="cuda")
        size = n * k * count * 2
        ref, us, bw = measure(
            lambda x=x, mats=mats: [F.linear(xx, w) for xx, w in zip(x, mats, strict=True)], count, size
        )
        row = {"n": n, "k": k, "count": count, "official_us": us, "official_GB_s": bw}
        wt = mats.transpose(-1, -2).contiguous().transpose(-1, -2)
        other, u2, b2 = measure(
            lambda x=x, wt=wt: [F.linear(xx, w) for xx, w in zip(x, wt, strict=True)], count, size
        )
        diff = sum((a != b).sum() for a, b in zip(ref, other, strict=True)).item()
        row.update(transposed_us=u2, transposed_GB_s=b2, transposed_diff=diff)
        fast_out, u3, b3 = measure(
            lambda x=x, mats=mats: [fast(w, xx) for xx, w in zip(x, mats, strict=True)], count, size
        )
        mismatch = sum((a != b).sum() for a, b in zip(ref, fast_out, strict=True)).item()
        row.update(hip_us=u3, hip_GB_s=b3, hip_diff=mismatch)
        print(row, flush=True)
        rows.append(row)
        args.out.write_text(json.dumps(rows, indent=2) + "\n", "utf8")
        if mismatch:
            raise RuntimeError("incorrect result")


if __name__ == "__main__":
    run()
