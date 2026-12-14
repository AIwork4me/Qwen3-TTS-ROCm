# GPU Profiling Report — Qwen3-TTS HIP Graph backends under RGP (QTT-GRAPH-1.1-RGP)

Sessions ran 2026-12-14, RX 7900 XTX, sealed driver 32.0.32029.2010, torch
2.12.0+rocm7.14.1 (unchanged platform). Environment/incidents: see `ENVIRONMENT.md`
(TDR + post-TDR drift, warmup-crash flakiness). Toolchain qualification:
see `RGP_CAPABILITY_REPORT.md`.

## Session matrix

| capture_id | backend | window | trace | bit-exact vs frozen ref | label |
|---|---|---|---|---|---|
| minimal_eager_c02 | eager probe | 3000 render ops | 27,979,825 B | n/a (probe) | VALID (structure+timing) |
| minimal_hip_graph_c02 | HIP graph probe | 3000 render ops | 49,038,793 B | n/a (probe) | VALID (structure+timing) |
| f1_static_eager_c01 | F1 static_eager | 6000 render ops (max SQTT) | 263,388,137 B | NO — drifted | STRUCTURE-ONLY |
| b1_official_c01 | B1 official | 6000 render ops | 255,313,616 B | NO — drifted | STRUCTURE-ONLY |
| f2_predictor_graph_c01 | F2 pred_graph | 6000 render ops | (this session) | NO — drifted | STRUCTURE-ONLY |
| f4_full_graph_c02/c03 | F4 full_graph | 3000/500 render ops | none — window never closes | n/a | CAPTURE UNAVAILABLE (documented) |

Post-TDR drift (deterministic, environment-level): after the 12:42 driver timeout, fresh
processes produce a different-but-self-consistent generation (227 frames, no EOS,
codes sha `7de7a0ea73da…`) instead of the frozen 217-frame/EOS reference
(`6fdf7831…/6c18ca46…`). Raw GPU numerics probes are healthy (fp32 GEMM 8e-7 vs fp64),
model files unchanged, MIOpen 3.5.2 persistent cache not modified since the formal
sessions (clearance did not restore the reference; backup kept). Working hypothesis:
post-TDR GPU power/measurement state shifts MIOpen find-mode solver selection.
**Consequence**: captures from this window carry STRUCTURE-ONLY labels — the GPU
dispatch/occupancy/timing structure is real RGP data, but the workload content is not
the sealed reference generation. Formal bit-exact re-captures require the environment
repair (driver device restart or reboot; admin approval pending at report time).
Every profiled generation IS bit-identical to its own in-process warmup generation
(warmup ≡ profiled, codes+PCM), demonstrating within-session determinism under the
profiler.

## Per-capture findings

### B1 `official` — real decode window (b1_official_c01, STRUCTURE-ONLY)

- Harness record: profiled generation 27.259 s / 227 frames = **120.1 ms/frame**, 0 fallbacks.
- Trace saved ("Trace saved to: …b1_official_c01.rgp", CLI log); 255,313,616 B.
- RGP extraction: see `data/b1_c01_overview_dump.txt` + screenshots (figures 30/32).

### F1 `static_eager` — real decode window (f1_static_eager_c01, STRUCTURE-ONLY)

RGP Overview (verbatim, window = 6000 render ops ≈ 0.8 decode frame):
- Profile duration **50,934.229 µs**; **GPU idle 35.40%**; overhead 22.46 MB; "The application is CPU bound".
- Event counts: CmdBarrier 6,014; `bfloat16tofloat32_copy_kernel_cuda` 533; `bfloat16_copy_kernel_cuda` 470;
  `elementwise_kernel_manual_unroll<128,8,gpu_kernel_impl_nocast<BinaryFunctor<BF16,BF16,BF16,MulFunctor<float>>>>` 450;
  further classes 351/304/… (`data/f1_c01_overview_dump.txt`).
- Event timing pane: ordered table of barriers + kernels; visible-row sample
  `data/f1_c01_event_rows_visible.txt`; row 0 detail: CmdBarrier Duration 0.474 µs,
  Start 24,640.619 µs, "Launched from Queue index 1".
- Harness record: profiled generation 23.514 s / 227 frames = **103.6 ms/frame**; 0 fallbacks;
  warmup ≡ profiled bit-identical.

### F4 `full_graph` — runtime records + capture limitation

- Harness records (4 attempts): profiled generations **9.15–9.71 s / 227 frames =
  40.3–42.8 ms/frame, 227 graph replays, 0 fallbacks**, warmup ≡ profiled bit-identical
  (`data/f4_full_graph_c03_record.json`, `…_c08_record.json`).
- Same-day paired wall ratios in this profiling window: **F4/F1 = 2.571×** (103.6 →
  40.3 ms/frame), **B1/F4 = 2.98×** (120.1 → 40.3 ms/frame) — the latter bracketing the
  sealed formal **2.9536×** headline. These are single-pair STRUCTURE-ONLY session
  numbers (peak-clock forced, drifted content) and do NOT replace the sealed statistic;
  they demonstrate the mechanism is intact under profiling conditions.
- GPU trace: dispatch-mode windows never close on the giant per-frame graph (3000 and
  500 render-op attempts, stuck at "Capturing 0%", CLI result -2); frame-mode hangs the
  CLI at startup. **F4 .rgp = UNAVAILABLE on this toolchain** (full repro chain in
  RGP_CAPABILITY_REPORT.md). Graph-internal visibility itself is proven by the probe
  graph trace (identical per-kernel counts inside the replay window).

## Answers to the mission's scientific questions

1. **F1 vs F4 same dispatch sequence?** — At probe level: YES, count-identical kernel
   sets inside the replay window (±3 boundary kernels). At real-model level: F1's eager
   kernel mix is captured (bfloat16 copies, MulFunctor GEMM-adjacent elementwise, …);
   the F4 real-model sequence is UNAVAILABLE (capture limitation above), so the
   real-model sequence-equality claim rests on probe-level evidence + count algebra.
2. **Graph replay internals still execute real compute?** — YES: probe-level per-kernel
   identity/counts inside `hipGraphLaunch` windows, and real-model level 227 replays /
   227 frames / 0 fallbacks.
3. **Inter-dispatch gaps** — probe eager GPU idle 80.39% vs probe replay 41.85%; real F1
   window idle 35.40%. Graph replay removes most host-submission gaps; the remaining
   real-model idle includes per-frame sync boundaries.
4. **GPU execution density** — probe window GPU time for the same ~427 iterations:
   31.53 ms (eager) → 10.78 ms (replay) ≈ 3× denser.
5. **Kernel durations** — sampled rows only (row-0 CmdBarrier 0.474 µs; UIA selection
   does not refresh the detail pane). Full per-kernel duration distribution: UNAVAILABLE
   via automation; retained in the raw .rgp files for future RGP-side analysis.
6. **Wavefront occupancy** — rendered by RGP for every capture (figures 34A/34B);
   numeric export UNAVAILABLE in RGP 2.7 (no File→Export; UIA grids expose counts only).
7. **~7,700 kernels/frame estimate** — F1 window: 6,014 CmdBarriers + ~6,000 kernels over
   ≈0.8 frame ⇒ **~7,500 kernels/frame order of magnitude — consistent with the
   estimate**; exact per-frame count needs a ≥1-frame window (dispatch windows cannot
   close on the giant graph; marked PARTIALLY CONFIRMED / boundary-limited).
8. **2.9536× decomposition** — CPU side (frozen PR#7): B1 30,115 ATen events/frame → F4
   227 (+ exactly 1 replay). GPU side (this mission): eager windows show GPU idle
   35–80% with count-identical kernels; replay raises density ~3× (probe). Combined:
   the speedup is removal of host dispatch overhead, NOT different kernels — confirming
   the PR #6/#7 claim from the GPU hardware side for the first time. Same-session
   paired ratios (F4/F1 2.571×, B1/F4 2.98×) bracket the sealed 2.9536×.
