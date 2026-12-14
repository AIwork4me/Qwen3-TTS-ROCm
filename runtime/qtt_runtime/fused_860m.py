"""Capture-only BF16 operations for the checked gfx1152 worker."""

import functools
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from . import Selection, UnsupportedGraph, checked_860m, ensure_runnable_attention, platform_info
from .checked_860m import CheckedF4
from .gemv_860m import kernel
from .gfx1152 import _exclusion
from .gfx1152_f4 import AlignedStep
from .miopen_860m import decoder

PROFILE = "860m-f4-v2"

HEADER = r"""
typedef unsigned short bf;
typedef unsigned int u32;
__device__ inline float fp(bf x){return __uint_as_float((u32)x << 16);}
__device__ inline bf b16(float x){
 u32 v=__float_as_uint(x);
 if((v&0x7fffffffU)>0x7f800000U)return 0x7fc0;
 return (v+0x7fffU+((v>>16)&1U))>>16;
}
"""
# Match the pinned torch reduction. Four consecutive values per thread,
# descending shared-memory halves, then ascending ROCm shuffle offsets.
# The direct FP32 rsqrt intrinsic differs from torch in low bits. Compute
# the reciprocal in double and round back to float before multiplying.
NORM = r"""extern "C" __global__ void unit_norm(const bf* __restrict__ x,const bf* __restrict__ weight,bf* __restrict__ out){
 const int lane=threadIdx.x, r=blockIdx.x*blockDim.y+threadIdx.y;
 const int idx=lane*4;
 const int off=r*N+idx;
 float a[4],s=0;
 #pragma unroll
 for(int i=0;i<4;++i){a[i]=fp(x[off+i]);s+=a[i]*a[i];}
 #if N>128
 __shared__ float sums[N/4];
 sums[lane]=s;
 for(int k=N/8;k>=32;k>>=1){
  __syncthreads();
  if(lane<k)sums[lane]+=sums[lane+k];
 }
 __syncthreads();
 s=sums[lane%32];
 #endif
 for(int j=1;j<32;j*=2)s+=__shfl_down(s,j,32);
 s=__shfl(s,0,32);
 float inv=(float)rsqrt((double)(s*(1.0f/N)+1.e-6f));

 #pragma unroll
 for(int i=0;i<4;++i)out[off+i]=b16(fp(weight[idx+i])*fp(b16(a[i]*inv)));
}"""
# For the pinned interleaved [24, 20, 20] layout only the first 60
# positions rotate between the three modalities. Repeat the first half.
ROTATE = r"""extern "C" __global__ void rotate(const bf* q,const bf* k,const bf* c,const bf* s,bf* a,bf* b) {
    int r=blockIdx.x,i=threadIdx.x;
    int j=i;
    #if MULTI
    j=i%64;
    if(j<60)j+=(j%3)*128;
    #endif
    const bf* x=(r<16)?q:k;
    bf* y=(r<16)?a:b;
    int start=(r<16?r:r-16)*128;
    float v=fp(x[start+i]);
    float t=fp(x[start+(i^64)]);
    // Keep both BF16 products and the addition as separate roundings.
    y[start+i]=b16(fp(b16(v*fp(c[j])))+fp(b16((i<64?-t:t)*fp(s[j]))));
}"""
# A block covers 256 four-element packs. The scaled keys stay in position
# order. Only the values use the v1 tail permutation. Scale = 128**(-1/4).
PACK = r"""typedef bf B4 __attribute__((ext_vector_type(4)));
typedef float F4 __attribute__((ext_vector_type(4)));
extern "C" __global__ void gather(const B4* k,const B4* v,const long long* order,F4* ks,F4* vv){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    int j=i/32;
    int r=j%WIDTH;
    int h=j/WIDTH;
    int col=i%32;
    int keyidx=(h*CAP+r)*32+col;
    int vidx=(h*CAP+(int)order[r])*32+col;
    if(r<CAP){
        B4 a=k[keyidx];
        F4 y;
        #pragma unroll
        for(int u=0;u<4;u++) y[u]=fp(a[u])*0.29730177875068026f;
        ks[keyidx]=y;
    }
    B4 b=v[vidx];
    F4 out;
    #pragma unroll
    for(int u=0;u<4;u++) out[u]=fp(b[u]);
    vv[i]=out;
}"""


@functools.lru_cache(None)
def compile_op(name, n):
    if (
        torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] != "gfx1152"
        or torch.cuda.current_device() != 0
    ):
        raise ValueError("unqualified device")
    if name == "unit_norm":
        source = f"#define N {n}\n" + HEADER + NORM
    elif name == "rotate":
        source = f"#define MULTI {n}\n" + HEADER + ROTATE
    elif name == "gather" and n in (255, 512, 1024):
        source = f"#define CAP {n}\n#define WIDTH {n // 8 * 8 + 7}\n" + HEADER + PACK
    else:
        raise ValueError("unsupported capture operation")
    return torch.cuda._compile_kernel(
        source, name, nvcc_options=["-O3", "-fno-fast-math", "-ffp-contract=off"]
    )


def dense(*tensors):
    return all(
        t.device == torch.device("cuda:0") and t.dtype == torch.bfloat16 and t.is_contiguous()
        for t in tensors
    )


def norm(x, w):
    n = x.shape[-1]
    group = 8 if n == 128 else 1
    y = torch.empty_like(x)
    compile_op("unit_norm", n)(grid=(x.numel() // n // group, 1, 1), block=(n // 4, group, 1), args=[x, w, y])
    return y


def rotate(q, k, c, s, multi):
    a, b = torch.empty_like(q), torch.empty_like(k)
    compile_op("rotate", int(multi))(grid=(24, 1, 1), block=(128, 1, 1), args=[q, k, c, s, a, b])
    return a, b


def gather(k, v, order):
    n = k.shape[-2]
    width = order.numel()
    ks = torch.empty_like(k[0], dtype=torch.float32)
    vv = torch.empty((8, width, 128), device=k.device, dtype=torch.float32)
    compile_op("gather", n)(grid=(width, 1, 1), block=(256, 1, 1), args=[k, v, order, ks, vv])
    return ks, vv


def aligned(r, module, query, key, value, attention_mask=None, scaling=None, **kw):
    if (
        not r.grouped
        or query.shape != (1, 16, 1, 128)
        or key.shape != (1, 8, r.cap, 128)
        or value.shape != key.shape
        or not dense(key, value)
        or key.data_ptr() % 8
        or value.data_ptr() % 8
        or r.order.device != key.device
        or r.order.dtype != torch.long
        or not r.order.is_contiguous()
        or r.order.numel() != r.cap // 8 * 8 + 7
        or scaling != 128**-0.5
        or attention_mask is None
    ):
        raise UnsupportedGraph("unexpected packed layout")
    ks, vv = gather(key, value, r.order)
    q = query.reshape(8, 2, 128).float() * (scaling**0.5)
    logits = q @ ks.transpose(-1, -2) + attention_mask[0].float()
    p = logits.softmax(-1).index_select(-1, r.order) * r.valid
    return (p @ vv).bfloat16().reshape(1, 1, 16, 128), None


@contextmanager
def ops(talker, flags):
    from qwen_tts.core.models import modeling_qwen3_tts as model

    with ExitStack() as stack:
        if "n" in flags:
            for m in talker.modules():
                if not isinstance(m, model.Qwen3TTSRMSNorm) or m.variance_epsilon != 1e-6:
                    continue

                def fn(x, mod=m, old=m.forward):
                    n = x.shape[-1]
                    if (
                        dense(x, mod.weight)
                        and mod.weight.shape == (n,)
                        and (
                            (n == 128 and x.numel() % 1024 == 0)
                            or (n == 1024 and x.numel() <= 2048)
                            or (n == 2048 and x.numel() == n)
                        )
                    ):
                        return norm(x, mod.weight)
                    return old(x)

                stack.enter_context(patch.object(m, "forward", fn))
        if "r" in flags:
            normal = model.apply_rotary_pos_emb
            multi = model.apply_multimodal_rotary_pos_emb

            def rot(q, k, cos, sin, *a, **kw):
                if (
                    q.shape == (1, 16, 1, 128)
                    and k.shape == (1, 8, 1, 128)
                    and dense(q, k, cos, sin)
                    and cos.numel() == sin.numel() == 128
                    and not a
                    and not kw
                ):
                    return rotate(q, k, cos, sin, False)
                return normal(q, k, cos, sin, *a, **kw)

            def mrot(q, k, cos, sin, section, interleaved, *a, **kw):
                if (
                    interleaved
                    and section == [24, 20, 20]
                    and q.shape == (1, 16, 1, 128)
                    and k.shape == (1, 8, 1, 128)
                    and dense(q, k, cos, sin)
                    and cos.shape == sin.shape == (3, 1, 1, 128)
                    and not a
                    and not kw
                ):
                    return rotate(q, k, cos, sin, True)
                return multi(q, k, cos, sin, section, interleaved, *a, **kw)

            stack.enter_context(patch.object(model, "apply_rotary_pos_emb", rot))
            stack.enter_context(patch.object(model, "apply_multimodal_rotary_pos_emb", mrot))
        if "g" in flags:
            stack.enter_context(patch.object(AlignedStep, "aligned", aligned))
        yield


class Tuned(CheckedF4):
    def __init__(self, tts, flags="nrg"):
        super().__init__(tts)
        self.flags = flags
        self.stats.update(profile=PROFILE)
        self.decode_ready = False

    def _generate(self, *args, **kw):
        self.decode_ready = False
        before = len(self.stats["fallbacks"])
        checks = self.stats["frame_checks"]
        result = super()._generate(*args, **kw)
        self.decode_ready = len(self.stats["fallbacks"]) == before and self.stats["frame_checks"] > checks
        return result

    def _runner(self, cap, pred):
        with ops(self.talker, self.flags):
            return super()._runner(cap, pred)


@contextmanager
def backend(tts, revision):
    info = platform_info()
    reason = _exclusion(tts, revision, info)
    ensure_runnable_attention()
    if (
        reason
        or torch.backends.cuda.fp16_bf16_reduction_math_sdp_allowed()
        or torch.cuda.current_device() != 0
    ):
        yield Selection("official", None, reason or "unexpected reduction or device", info)
        return
    try:
        for k in (1024, 2048, 3072, 6144):
            kernel(k)
        for k in (128, 1024, 2048):
            compile_op("unit_norm", k)
        for m in (0, 1):
            compile_op("rotate", m)
        for cap in (255, 512, 1024):
            compile_op("gather", cap)
    except (ImportError, AttributeError, OSError, RuntimeError):
        with checked_860m.backend(tts, revision) as original:
            yield original
        return
    with Tuned(tts) as runtime, decoder(tts.model.speech_tokenizer, runtime):
        yield Selection("full_graph", runtime, PROFILE + " / fused normalization, RoPE and KV packing", info)
