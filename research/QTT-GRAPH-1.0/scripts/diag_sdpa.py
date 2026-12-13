#!/usr/bin/env python
"""diag_sdpa.py — QTT-GRAPH-1.0 / R1: which SDPA backends actually RUN (eager,
no graph) on Windows native ROCm gfx1100 / torch 2.12.0+rocm7.14.1.

The official loader defaults to attn_implementation="sdpa"; the first talker
prefill died with hipErrorInvalidValue. This isolates backend x shape x mask.

Calls mirror transformers 4.57.3 integrations/sdpa_attention.py exactly:
  mask is None  -> enable_gqa=True with the native 8-kv-head tensors,
                   is_causal = (q_len > 1)
  mask present  -> repeat_kv(key, 2) materialised to 16 heads + additive mask

Each backend runs in its own subprocess (HIP errors can be sticky); errors are
surfaced with an explicit synchronize after every launch.

  .venv/Scripts/python.exe diag_sdpa.py              # all backends, aggregate
  .venv/Scripts/python.exe diag_sdpa.py --backend flash
Output: research/QTT-GRAPH-1.0/evidence/r1/sdpa_eager_diag.json
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import warnings

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "evidence", "r1", "sdpa_eager_diag.json")
DEV = "cuda"
BACKENDS = {"math": "MATH", "flash": "FLASH_ATTENTION", "mem_eff": "EFFICIENT_ATTENTION", "auto": None}


def cases():
    """(name, q_heads, kv_heads, q_len, kv_len, mask_kind, dtype) — head_dim 128."""
    bf = torch.bfloat16
    out = []
    for L in (64, 512):
        out += [(f"talker_prefill L={L} causal_nomask", 16, 8, L, L, None, bf),
                (f"talker_prefill L={L} additive_mask", 16, 8, L, L, "causal_f", bf),
                (f"talker_prefill L={L} bool_mask", 16, 8, L, L, "causal_b", bf),
                (f"talker_prefill L={L} leftpad_mask", 16, 8, L, L, "pad_b", bf)]
    for N in (17, 100, 512, 2048):
        out += [(f"talker_decode N={N} nomask", 16, 8, 1, N, None, bf),
                (f"talker_decode N={N} float_mask_zero", 16, 8, 1, N, "zero_f", bf),
                (f"talker_decode N={N} float_mask_tailmin", 16, 8, 1, N, "tail_f", bf),
                (f"talker_decode N={N} bool_mask", 16, 8, 1, N, "all_b", bf)]
    out += [("predictor_prefill L=2 causal_nomask", 16, 8, 2, 2, None, bf),
            ("predictor_prefill L=2 additive_mask", 16, 8, 2, 2, "causal_f", bf),
            ("predictor_prefill L=16 causal_nomask", 16, 8, 16, 16, None, bf)]
    for L in (8, 16, 32, 48, 63, 65, 128):
        out.append((f"talker_prefill L={L} causal_nomask", 16, 8, L, L, None, bf))
    for H in (1, 2, 4, 8):                                # no GQA
        out.append((f"prefill L=64 H={H} causal_nomask", H, H, 64, 64, None, bf))
    # dtype sweep for the two fused backends
    for dt, tag in ((torch.float16, "fp16"), (torch.float32, "fp32")):
        out += [(f"talker_prefill L=64 causal_nomask {tag}", 16, 8, 64, 64, None, dt),
                (f"talker_decode N=100 nomask {tag}", 16, 8, 1, 100, None, dt),
                (f"prefill L=64 H=8 causal_nomask {tag}", 8, 8, 64, 64, None, dt)]
    # batch > 1 and non-causal
    out += [("talker_prefill L=64 noncausal_nomask", 16, 8, 64, 64, "noncausal", torch.bfloat16)]
    return out


def repeat_kv(x, n_rep):
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


def make_mask(kind, Lq, Lk, dtype):
    i = torch.arange(Lq, device=DEV)[:, None]
    j = torch.arange(Lk, device=DEV)[None, :]
    off = Lk - Lq
    if kind == "causal_f":
        return torch.where(j <= i + off, 0.0, torch.finfo(dtype).min).to(dtype)[None, None]
    if kind == "causal_b":
        return (j <= i + off)[None, None]
    if kind == "pad_b":                                  # 3 left-pad keys masked
        m = j <= i + off
        m[:, :3] = False
        return m[None, None]
    if kind == "zero_f":
        return torch.zeros(1, 1, Lq, Lk, device=DEV, dtype=dtype)
    if kind == "tail_f":
        m = torch.zeros(1, 1, Lq, Lk, device=DEV, dtype=dtype)
        m[..., -1:] = torch.finfo(dtype).min
        return m
    if kind == "all_b":
        return torch.ones(1, 1, Lq, Lk, device=DEV, dtype=torch.bool)
    raise ValueError(kind)


def run_backend(backend: str) -> dict:
    warnings.filterwarnings("ignore")
    all_kernels = [SDPBackend.MATH, SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    kernels = [getattr(SDPBackend, BACKENDS[backend])] if BACKENDS[backend] else all_kernels
    rows = {}
    for name, hq, hkv, Lq, Lk, kind, dt in cases():
        torch.manual_seed(0)
        q = torch.randn(1, hq, Lq, 128, device=DEV, dtype=dt)
        k = torch.randn(1, hkv, Lk, 128, device=DEV, dtype=dt)
        v = torch.randn(1, hkv, Lk, 128, device=DEV, dtype=dt)
        try:
            with sdpa_kernel(kernels):                   # fresh context per call
                if kind is None:                          # transformers: use_gqa_in_sdpa
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=Lq > 1, enable_gqa=True)
                elif kind == "noncausal":                 # GQA, no mask, is_causal False
                    o = F.scaled_dot_product_attention(q, k, v, is_causal=False, enable_gqa=True)
                else:                                    # transformers: repeat_kv + mask
                    kk, vv = repeat_kv(k, hq // hkv), repeat_kv(v, hq // hkv)
                    m = make_mask(kind, Lq, Lk, torch.bool if kind.endswith("_b") else dt)
                    o = F.scaled_dot_product_attention(q, kk, vv, attn_mask=m, is_causal=False)
            torch.cuda.synchronize()                     # surface async HIP errors here
            rows[name] = {"ok": True, "sum": round(o.float().abs().sum().item(), 1)}
        except Exception as e:  # noqa: BLE001
            rows[name] = {"ok": False, "err": f"{type(e).__name__}: {str(e).splitlines()[0][:110]}"}
        print(f"[{backend}] {name:<46} {'ok' if rows[name]['ok'] else rows[name]['err']}", flush=True)
    return {"backend": backend, "torch": torch.__version__, "hip": torch.version.hip,
            "device": torch.cuda.get_device_name(0), "rows": rows}


def main() -> int:
    if len(sys.argv) > 2 and sys.argv[1] == "--backend":
        print("@@JSON@@" + json.dumps(run_backend(sys.argv[2])))
        return 0
    results = {}
    for b in BACKENDS:
        p = subprocess.run([sys.executable, os.path.abspath(__file__), "--backend", b],
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        line = [l for l in p.stdout.splitlines() if l.startswith("@@JSON@@")]
        if line:
            results[b] = json.loads(line[0][8:])
        else:
            results[b] = {"backend": b, "rows": {}, "crash": p.stderr[-600:]}
            print(f"[{b}] PROCESS CRASH rc={p.returncode}:\n{p.stderr[-600:]}")
    names = [c[0] for c in cases()]
    table = []
    math = results["math"]["rows"]
    for n in names:
        row = {"case": n}
        for b in BACKENDS:
            r = results[b]["rows"].get(n)
            row[b] = "ok" if r and r.get("ok") else ((r or {}).get("err", "not-run")[:48])
            if b != "math" and r and r.get("ok") and math.get(n, {}).get("ok"):
                row[f"sum_eq_math[{b}]"] = r["sum"] == math[n]["sum"]
        table.append(row)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "results": results, "table": table}, f, indent=1)
    w = max(len(n) for n in names)
    for row in table:
        print(f"{row['case']:<{w}}  math={row['math']:<5} flash={row['flash'][:40]:<42} "
              f"mem_eff={row['mem_eff'][:26]:<28} auto={row['auto'][:40]}")
    print("ok counts of %d: " % len(table) + " ".join(
        f"{b}={sum(r[b] == 'ok' for r in table)}" for b in BACKENDS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
