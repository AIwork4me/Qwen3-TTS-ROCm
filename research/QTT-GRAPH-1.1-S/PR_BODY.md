# QTT-GRAPH-1.1-S — Bit-Exact ~3× Acceleration of Official PyTorch Inference (Draft)

**Mission**: on Windows Native ROCm + RX 7900 XTX (gfx1100), with Qwen3-TTS 1.7B official
weights, BF16, official PyTorch ops and official sampling semantics unchanged, prove a
**strictly bit-exact ~3× end-to-end speedup** of official PyTorch-native inference using
HIP Graph capture/replay — with a reproducible, auditable scientific record.

**Baseline**: PR #3 (QTT-GRAPH-1.0-R1, merge `7d26f05b`). This draft builds on it; main is
never auto-merged.

**Lineage note**: this branch was co-developed with the concurrent QTT-GRAPH-1.1 (QGC13–QGC16)
session on the same working tree (commits `53f7640`, `e61fa09`, `45ee3ed`, `2c78593` — RVL
integration, gfx1100 requalification, qtt_runtime package, QGC15 RNG-safe SDPA probe). Those
commits are part of this branch's history/tree; PR #4 (`research/qtt-graph-1.1`) carries the
same content from that session. The QGC15 startup-probe fix does not affect any evidence here
(the probe runs before per-request seeding; all 60 formal records are bit-exact with
cross-process hash identity regardless of which revision a process loaded).

## What this PR adds

1. **QTS01 ablation with the missing F1 control** — new `static_eager` backend runs the exact
   F4 computation (StaticCache + device-side 4D mask + per-frame predictor) eagerly, no graph.
   Attribution (all bit-exact): loop simplification ≈1.0×, StaticCache+mask ≈1.2×, **pure
   graph replay ≈2.55× more** (F4 ≈3.0×). F5 ≈ F4 within noise → F4 is the headline.
   (`research/QTT-GRAPH-1.1-S/ABLATION_REPORT.md`)
2. **QTS02 strict qualification** — T1–T9 fixed-trajectory evidence reused (465/465 predictor
   steps, buckets 512/1024/2048); NEW no-reseed RNG-stream continuity proof (capture and
   mid-loop fallback leave the philox stream exactly eager); capture-order matrix with
   replay-counter path proofs.
3. **QTS03 correctness fixes** — `verify_sampling.py` L2 verdict repaired (the r5 record was a
   FALSE PASS: fallback+complete ≠ bit-exact; corrected in `CORRECTIONS.md`, original evidence
   kept); OPEN-1 bounded closure with structural stacking guard; OPEN-2 (GQA) rejected and
   unreachable. (`RNG_CACHE_FALLBACK_CORRECTNESS.md`)
4. **QTS04 capacity boundary** — capacity bucket vs effective KV vs configured tokens vs
   actual frames separated; fresh C1–C3 cells + F2-long bounded probe; honest verified range
   statement (e2e bit-exact to kv≈900; fixed-length probes beyond; refused >2048; vd_long
   non-exact = `REJECTED_FROM_BIT_EXACT_CLAIM`). (`EXACT_CAPACITY_BOUNDARY.md`)
5. **QTS05 formal confirmation** — preregistered (hash frozen in ledger BEFORE runs):
   5 cold processes × 3 seeds × 4 scenarios × {B1, F4}, natural EOS, warm pairs only.
   (`FORMAL_HEAD_TO_HEAD_REPORT.md`)
6. **QTS06 statistics** — `summarize_h2h.py` repaired (paired medians + paired bootstrap,
   process-tag dimension in reference indexing, CI=null for single samples, smoke quarantine,
   joint realtime CI, warmup capture surfacing) and `fill_report.py` B2 labeling root-caused;
   formal-matrix statistics with process-cluster bootstrap. (`STATISTICAL_AND_MECHANISM_REPORT.md`)
7. **QTS07 delivery** — `FINAL_REPORT.md`, `ACCEPTANCE_MATRIX.md`, `EXPERIMENT_PROTOCOL.md`,
   append-only `EXPERIMENT_LEDGER.jsonl`, `REPRODUCE.md`, `SHA256SUMS`.

## Headline claim (exact wording in FINAL_REPORT.md)

> Compared with the runnable official native PyTorch inference (SDPA MATH) on Windows ROCm,
> the fused HIP-graph runtime reproduces codec tokens and PCM bit-for-bit and accelerates
> end-to-end generation by ≈3× (preregistered geomean of the two VoiceDesign scenarios;
> per-scenario paired medians and CI95 in the formal report; 5 independent processes each).

## Not in scope (by mission)

Human listening tests, MOS/CER/WER/speaker-similarity, product integration, other GPUs or
platforms, FlashAttention/Triton/GQA work, quantisation/distillation, >3× targets. B0 (default
fused SDPA) cannot run on this platform — it is never used as a comparison baseline.
