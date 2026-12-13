#!/usr/bin/env python
"""diag_multinomial.py — QTT-GRAPH-1.0 / R1: characterise torch.multinomial on
Windows native ROCm gfx1100 (torch 2.12.0+rocm7.14.1).

Motivation (QG02/G06 raw evidence): eager AND graph multinomial over
p=[.5,.3,.15,.05] put ~98.4% of 4000 draws on category 0 (expected 50%).
Official HF sampling (transformers/generation/utils.py::_sample) is
`torch.multinomial(softmax(scores), 1)` in the scores' dtype, so this decides
whether the official baseline itself samples from the intended distribution.

Discriminating hypotheses (a uniform p cannot separate them):
  H0 correct           : P(i) = p_i
  H1 power/temperature : P(i) ∝ p_i^x
  H2 min-of-k uniforms : P(i) = q_{i-1}^k - q_i^k ,  q_i = 1 - cdf_i

Output: research/QTT-GRAPH-1.0/evidence/r1/multinomial_diag.json
"""
from __future__ import annotations

import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "evidence", "r1", "multinomial_diag.json")
DEV = "cuda"
N = 200_000


def counts_gpu(p: torch.Tensor, dtype: torch.dtype, n: int) -> list[int]:
    """n draws from torch.multinomial(probs, 1, replacement=True) on the GPU."""
    pt = p.to(dtype).to(DEV)
    torch.manual_seed(1234)
    c = torch.zeros(p.numel(), dtype=torch.long, device=DEV)
    done, chunk = 0, 65536
    while done < n:
        b = min(chunk, n - done)
        idx = torch.multinomial(pt.expand(b, -1), 1, replacement=True)[:, 0]
        c += torch.bincount(idx, minlength=p.numel())
        done += b
    return c.tolist()


def counts_cpu(p: torch.Tensor, dtype: torch.dtype, n: int) -> list[int]:
    torch.manual_seed(1234)
    idx = torch.multinomial(p.to(dtype).expand(n, -1), 1, replacement=True)[:, 0]
    return torch.bincount(idx, minlength=p.numel()).tolist()


def fit(p: list[float], counts: list[int], n: int) -> dict:
    """chi2 of the observed counts under H0 and the best H1 / H2 member."""
    nz = [i for i, v in enumerate(p) if v > 0]

    def chi2(model: list[float]) -> float:
        return sum((counts[i] - model[i] * n) ** 2 / (model[i] * n)
                   for i in nz if model[i] * n > 1e-6)

    def power(x: float) -> list[float]:
        s = sum(u ** x for u in p)
        return [v ** x / s for v in p]

    def minofk(k: int) -> list[float]:
        cdf = [sum(p[: i + 1]) for i in range(len(p))]
        q = [1.0] + [1.0 - c for c in cdf]
        return [q[i] ** k - q[i + 1] ** k for i in range(len(p))]

    bx = min(((x, chi2(power(x))) for x in (0.25, 0.5, 1, 1.5, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16)),
             key=lambda t: t[1])
    bk = min(((k, chi2(minofk(k))) for k in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32)),
             key=lambda t: t[1])
    return {"H0_chi2": round(chi2(p), 1), "chi2_crit_p001": round(_crit(len(nz)), 1),
            "H1_best_x": bx[0], "H1_chi2": round(bx[1], 1),
            "H2_best_k": bk[0], "H2_chi2": round(bk[1], 1)}


def _crit(dof: int) -> float:
    """chi2 99.9% critical value (dof = support-1), table for small dof."""
    table = {1: 10.83, 2: 13.82, 3: 16.27, 4: 18.47, 5: 20.52, 6: 22.46, 7: 24.32}
    return table.get(dof, dof + 3.0 * (2 * dof) ** 0.5)  # Cornish-Fisher tail approx


def simple_case(name: str, p: list[float], dtype=torch.float32, cpu_ref: bool = False) -> dict:
    t = torch.tensor(p)
    row = {"case": name, "p": [round(v, 4) for v in p[:8]] + (["…"] if len(p) > 8 else []),
           "n_nonzero": sum(v > 0 for v in p)}
    c = counts_gpu(t, dtype, N)
    row["gpu_counts"] = c[:8] + (["…"] if len(p) > 8 else [])
    row["gpu_share"] = [round(v / N, 4) for v in c[:8]] + (["…"] if len(p) > 8 else [])
    if cpu_ref:
        cc = counts_cpu(t, dtype, 50_000)
        row["cpu_share"] = [round(v / 50_000, 4) for v in cc[:8]]
    row.update(fit(p, c, N))
    return row


def tts_shape(scale: float, dtype_name: str) -> dict:
    """Replicates HF _sample on the talker: bf16 logits -> /T -> top-k -> softmax -> multinomial."""
    dtype = {"bf16": torch.bfloat16, "f32": torch.float32}[dtype_name]
    torch.manual_seed(7)
    logits = (torch.randn(1, 3072) * scale).to(dtype).to(DEV)
    scores = logits / 0.9                                        # TemperatureLogitsWarper
    thr = torch.topk(scores, 50).values[..., -1:]                # TopKLogitsWarper
    scores = scores.masked_fill(scores < thr, torch.finfo(dtype).min)
    probs = torch.softmax(scores, -1)                            # stays in scores dtype
    expected = torch.softmax(scores.float(), -1)[0]              # reference law (fp32 view)
    torch.manual_seed(1234)
    idx = torch.multinomial(probs.expand(N, -1), 1, replacement=True)[:, 0]
    c = torch.bincount(idx, minlength=3072)
    nz = torch.nonzero(expected).flatten()
    e, o = (expected[nz] * N).tolist(), c[nz].tolist()
    chi = sum((oi - ei) ** 2 / ei for oi, ei in zip(o, e))
    top = torch.topk(expected, 5).indices.tolist()
    return {"case": f"tts_shape randn*{scale} temp.9 top-k50 {dtype_name} V=3072",
            "n_nonzero": int(nz.numel()), "expected_top5": [round(expected[i].item(), 4) for i in top],
            "observed_top5": [round(c[i].item() / N, 4) for i in top],
            "H0_chi2": round(chi, 1), "chi2_crit_p001": round(_crit(int(nz.numel()) - 1), 1),
            "p_max_expected": round(expected.max().item(), 4),
            "p_max_observed": round(c[expected.argmax()].item() / N, 4)}


def main() -> int:
    res = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "torch": torch.__version__,
           "hip": torch.version.hip, "device": torch.cuda.get_device_name(0), "N": N, "cases": []}
    skew = [0.5, 0.3, 0.15, 0.05]
    res["cases"] += [
        simple_case("skew [.5,.3,.15,.05] f32 (G06 input)", skew, cpu_ref=True),
        simple_case("asc [.1,.2,.3,.4] f32", [0.1, 0.2, 0.3, 0.4]),
        simple_case("desc [.4,.3,.2,.1] f32", [0.4, 0.3, 0.2, 0.1]),
        simple_case("2cat [.9,.1] f32", [0.9, 0.1]),
        simple_case("flat8 f32", [1 / 8] * 8),
        simple_case("skew8 f32", [0.5, 0.2, 0.1, 0.05, 0.05, 0.04, 0.03, 0.03]),
    ]
    for L in (8, 16, 64, 128, 2048, 3072):          # zero padding to realistic vocab sizes
        res["cases"].append(simple_case(f"skew zero-padded to {L} f32", skew + [0.0] * (L - 4)))
    for dt, tag in ((torch.bfloat16, "bf16"), (torch.float16, "fp16")):
        res["cases"].append(simple_case(f"skew [.5,.3,.15,.05] {tag}", skew, dt))
        res["cases"].append(simple_case(f"asc [.1,.2,.3,.4] {tag}", [0.1, 0.2, 0.3, 0.4], dt))
    for scale in (1.0, 3.0):
        res["cases"].append(tts_shape(scale, "bf16"))
        res["cases"].append(tts_shape(scale, "f32"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=1)
    for r in res["cases"]:
        print(f"{r['case']:<52} share={r.get('gpu_share', r.get('observed_top5'))} "
              f"H0={r['H0_chi2']}(crit {r['chi2_crit_p001']}) "
              f"H1x={r.get('H1_best_x','-')} H2k={r.get('H2_best_k','-')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
