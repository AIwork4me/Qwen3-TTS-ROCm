"""Try splitting the predictor's first two vectors. Record and reject numerical changes."""

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from bench_860m_gemv import measure
from qtt_runtime.fused_860m import HEADER
from qtt_runtime.gemv_860m import fast

# Five further trial FP32 reduction orders. Diagnostic only. No model is patched.
TRIAL = r"""
extern "C" __global__ void scan(const bf* w,const bf* x,bf* y){
 int row=threadIdx.x+blockIdx.x*blockDim.x;
 const bf* in=x+blockIdx.y*K;
 w+=row*K;
 bf* dst=y+blockIdx.y*N+row;
 float acc[6]={};
 for(int i=0;i<K;i+=16){
    float vec[16];
    #pragma unroll
    for(int u=0;u<16;u++){
       float term=fp(in[i+u])*fp(w[i+u]);vec[u]=term;
       acc[0]+=term;
       acc[1+(u%2)]+=term;
    }
    float a=0,b=0;
    #pragma unroll
    for(int u=0;u<8;u++){a+=vec[u];b+=vec[u+8];}
    acc[3]+=a+b;
    acc[4]+=a;
    acc[4]+=b;
    for (int d=1;d<16;d*=2)
       for(int t=0;t<16;t+=2*d) vec[t]+=vec[t+d];
    acc[5]+=vec[0];
 }
 dst[0]=b16(acc[0]);
 dst[2*N]=b16(acc[1]+acc[2]);
 for(int j=3;j<=5;j++)dst[(j-1)*2*N]=b16(acc[j]);
}
"""


@torch.inference_mode()
def run():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(702)
    rows = []
    for n, k, m in [(1024, 1024, 10), (2048, 1024, 6), (1024, 2048, 5), (3072, 1024, 10), (1024, 3072, 5)]:
        count = m * 3
        x = torch.randn((count, 2, k), device="cuda", dtype=torch.bfloat16)
        w = torch.randn((count, n, k), device="cuda", dtype=torch.bfloat16)
        items = list(zip(x, w, strict=True))
        traffic = n * k * count * 2
        a, ta, ba = measure(lambda items=items: [F.linear(u, v) for u, v in items], count, traffic)
        b, tb, _ = measure(
            lambda items=items: [torch.stack([fast(v, u[0]), fast(v, u[1])]) for u, v in items],
            count,
            traffic,
        )
        diff = sum((e != f).sum() for e, f in zip(a, b, strict=True)).item()
        row = {
            "n": n,
            "k": k,
            "calls": m,
            "official_us": ta,
            "stock_GB_s": ba,
            "split_us": tb,
            "diff": diff,
            "outputs": count * n * 2,
        }
        print(row, flush=True)
        rows.append(row)
    torch.manual_seed(707)
    for row in rows:
        n, k = row["n"], row["k"]
        v = torch.randn((24, n, k), device="cuda", dtype=torch.bfloat16)
        x = torch.randn((24, 2, k), device="cuda", dtype=v.dtype)
        kn = torch.cuda._compile_kernel(
            f"#define N {n}\n#define K {k}\n" + HEADER + TRIAL,
            "scan",
            nvcc_options=["-O3", "-fno-fast-math", "-ffp-contract=off"],
        )
        res = torch.empty((24, 5, 2, n), device="cuda", dtype=x.dtype)
        ref = torch.stack([F.linear(u, w) for u, w in zip(x, v, strict=True)])
        for w, u, r in zip(v, x, res, strict=True):
            kn(grid=(n // 128, 2, 1), block=(128, 1, 1), args=[w, u, r])
        row["trial_diff"] = (res != ref[:, None]).sum(dim=(0, 2, 3)).tolist()
        print(n, k, row["trial_diff"])
    args.out.write_text(json.dumps(rows, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    run()
