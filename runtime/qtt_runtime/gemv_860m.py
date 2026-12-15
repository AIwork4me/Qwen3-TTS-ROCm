"""Experimental vectorized BF16 matrix-vector path for pinned gfx1152 only.

Use one 32-lane wave per output row. Preserve the observed 256 FP32
partial sums and pair order. The input, weight and final rounding stay BF16.
This kernel is only used inside the isolated F4 graph capture.
"""

import functools
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

src = r"""
typedef unsigned short u16;
typedef unsigned int u32;
typedef u16 Pack __attribute__((ext_vector_type(8)));
__device__ inline float fp(u16 a){return __uint_as_float((u32)a<<16);}
__device__ inline u16 b16(float a){
    u32 u=__float_as_uint(a);
    if ((u&0x7fffffffU)>0x7f800000U) return 0x7fc0;
    return (u+0x7fffU+((u>>16)&1U))>>16;
}
extern "C" __global__ void project(const u16* __restrict__ w,const u16* __restrict__ x,u16* __restrict__ y) {
    const int t=threadIdx.x+blockDim.x*blockIdx.x;
    const int row=t/32;
    const int lane=t%32;
    float s[8]={};
    #pragma unroll 4
    for(int offset=0;offset<K;offset+=256) {
        Pack a=*(const Pack*)(w+row*K+offset+lane*8);
        Pack b=*(const Pack*)(x+offset+lane*8);
        #pragma unroll
        for(int j=0;j<8;++j) {
            s[j]=__builtin_fmaf(fp(a[j]),fp(b[j]),s[j]);
        }
    }
    #pragma unroll
    for(int d=16;d;d>>=1){
        #pragma unroll
        for(int j=0;j<8;++j)
            s[j]+=__shfl_down(s[j],d,32);
    }
    #pragma unroll
    for(int d=4;d;d>>=1){
        #pragma unroll
        for(int j=0;j<d;++j)
            s[j]+=s[j+d];
    }
    if(lane==0) y[row]=b16(s[0]);
}
"""


@functools.lru_cache(None)
def kernel(k):
    if (
        k not in (1024, 2048, 3072, 6144)
        or torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1152"
        or torch.cuda.current_device() != 0
    ):
        raise ValueError("Unsupported device or inner dimension")
    return torch.cuda._compile_kernel(
        f"#define K {k}\n" + src, "project", nvcc_options=["-O3", "-fno-fast-math"]
    )


def fast(w, x):
    n, k = w.shape
    if (
        n not in (1024, 2048, 3072, 6144)
        or x.shape[-1] != k
        or x.numel() != k
        or not w.is_contiguous()
        or not x.is_contiguous()
        or w.dtype != torch.bfloat16
        or x.dtype != torch.bfloat16
        or w.device != torch.device("cuda:0")
        or x.device != w.device
        or x.data_ptr() % 16
        or w.data_ptr() % 16
        or torch.is_grad_enabled()
    ):
        raise ValueError("Expected aligned contiguous BF16 matrix and single vector in inference mode")
    out = torch.empty((*x.shape[:-1], n), device=x.device, dtype=x.dtype)
    kernel(k)(grid=(n // 4, 1, 1), block=(128, 1, 1), args=[w, x, out])
    return out


@contextmanager
def projections(talker):
    """Scoped to one instance and capture. Leave prefill and biased layers alone."""
    with ExitStack() as stack:
        for mod in talker.modules():
            if (
                type(mod) is not torch.nn.Linear
                or mod.bias is not None
                or mod.in_features not in (1024, 2048, 3072, 6144)
                or mod.out_features not in (1024, 2048, 3072, 6144)
            ):
                continue

            def project(x, m=mod, fn=mod.forward):
                if x.numel() != m.in_features or not x.is_contiguous():
                    return fn(x)
                return fast(m.weight, x)

            stack.enter_context(patch.object(mod, "forward", project))
        yield
