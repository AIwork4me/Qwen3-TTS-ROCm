# GPU Profiling Report — Qwen3-TTS HIP Graph backends under RGP (QTT-GRAPH-1.1-RGP, rev. R2)

Sessions ran 2026-12-14 on RX 7900 XTX, driver 32.0.32029.2010, torch 2.12.0+rocm7.14.1.
Environment, incidents and post-restart re-verification: `ENVIRONMENT.md`.
Toolchain qualification: `RGP_CAPABILITY_REPORT.md`.
Large-graph capture analysis: `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md` (new in R2).
Reference recovery status: `REFERENCE_RECOVERY_REPORT.md` (new in R2).

> **Revision note (R2).** This revision applies the seven claim corrections required by
> mission QTT-GRAPH-1.1-RGP-R2 and adds the mission-independent large-graph result. Where a
> number below comes from the *minimal probe* it is now labelled as such and is **not**
> presented as a property of Qwen3-TTS. No sealed performance number is changed.

## Evidence classes used in this document

| class | meaning |
|---|---|
| **A — MINIMAL PROBE, DIRECT** | Measured from `minimal_eager_c02` / `minimal_hip_graph_c02`. Real RGP data, but about a synthetic probe graph, not Qwen3-TTS. |
| **B — MODEL, STRUCTURE-ONLY** | Real RGP data from a Qwen3-TTS backend whose generated content is **not** the frozen reference (post-TDR drift). Kernel/dispatch structure is real; the workload is not the sealed one. |
| **C — SEALED FORMAL PERFORMANCE** | The frozen QTT-GRAPH-1.1-S result (**2.9536×**, 60/60 bit-exact). Unchanged, not re-run, not re-litigated. |
| **D — HARDWARE EVIDENCE NOT OBTAINED** | The real F4 GPU dispatch timeline. Still not obtained in R2. |

## Session matrix

| capture_id | backend | window | trace | reference match | class |
|---|---|---|---|---|---|
| minimal_eager_c02 | probe eager | 3000 render ops | 27,979,825 B | n/a (probe) | A |
| minimal_hip_graph_c02 | probe HIP graph (≈700 nodes/replay) | 3000 render ops | 49,038,793 B | n/a (probe) | A |
| f1_static_eager_c01 | F1 static_eager | 6000 render ops (max SQTT) | 263,388,137 B | NO — drifted | B |
| b1_official_c01 | B1 official | 6000 render ops | 255,313,616 B | NO — drifted | B |
| f2_predictor_graph_c01 | F2 pred_graph | 6000 render ops | 252,680,264 B | NO — drifted | B |
| f4_full_graph_c02/c03 | F4 full_graph | 3000 / 500 render ops | **none** | n/a | D |

## Corrections to previously published claims

1. **Probe count-identity does not generalise.** The minimal probe shows that HIP graph
   replay executes the *same kernels, the same number of times*, as eager execution of the
   same probe computation (±3 boundary kernels). This says nothing about whether the full
   Qwen3-TTS **F1** and **F4** dispatch sequences are identical, and nothing about whether
   the real F4 kernel count is unchanged. Those remain **unproven** (class D for F4).
2. **31.527 ms → 10.782 ms is a probe capture-window measurement.** It is the GPU time
   spanned by the two *probe* capture windows (eager vs graph replay, class A). It is not a
   Qwen3-TTS frame time and not a speedup measurement.
3. **GPU idle 80.39 % → 41.85 % is a probe result.** Likewise class A, probe windows only.
   The real-model F1 window's 35.40 % (class B) is a different measurement on a drifted
   workload and must not be placed in the same series as the probe numbers.
4. **"≈7,500 kernels/frame" is an order-of-magnitude estimate from a partial window.** The
   F1 capture window spans ≈0.8 decode frames; the figure is a local-window extrapolation
   and is **not** an exact per-frame kernel count. It is marked PARTIAL.
5. **B1/F4 2.98× and F1/F4 2.571× are informal wall-clock pairs.** They were taken in a
   drifted, peak-clock-forced session, and **F4 never produced an RGP trace**. They do not
   replace the sealed statistic and are not independent confirmations of it.
6. **The sealed 2.9536× is not wholly attributable to host launch overhead.** The probe
   demonstrates that GPU-side dispatch density rises under graph replay (class A), so other
   contributions cannot be excluded. Host-side submission remains the dominant, sealed
   explanation (class C); "entirely host launch" is not claimed.
7. **The real F4 kernel count is not proven constant.** The probe's per-kernel count equality
   is a probe-graph property. The real F4 sequence was never captured (class D).

## Additional R2 correction: probe graph size

The minimal probe graph contains **≈700 kernel nodes per replay**, not ≈7. `tiny_chain`
performs 100 steps of 7 kernel launches; ≈7 is the kernels-per-step. This follows from the
pack's own counts: a 3000-dispatch window holds ≈428 copies of each of the 7 kernel types
⇒ ≈428 chain steps ⇒ ≈4.3 replays ⇒ ≈700 nodes/replay. Node counts in the R2 reproducer are
now **API-queried** through `hipGraphGetNodes` on a real `hipGraph_t`.

## Per-capture findings

### B1 `official` (b1_official_c01, class B)

- Harness record: profiled generation 27.259 s / 227 frames = **120.1 ms/frame**, 0 fallbacks.
- Trace: 255,313,616 B. RGP extraction: `data/b1_c01_overview_dump.txt` + figures 30/32.

### F1 `static_eager` (f1_static_eager_c01, class B)

RGP Overview (verbatim, window = 6000 render ops ≈ 0.8 decode frame):
- Profile duration **50,934.229 µs**; **GPU idle 35.40 %**; overhead 22.46 MB; "The
  application is CPU bound".
- Event counts: CmdBarrier 6,014; `bfloat16tofloat32_copy_kernel_cuda` 533;
  `bfloat16_copy_kernel_cuda` 470; `elementwise_kernel_manual_unroll<...MulFunctor<float>>>`
  450; further classes 351/304/… (`data/f1_c01_overview_dump.txt`).
- Event timing pane: ordered table of barriers + kernels; visible-row sample
  `data/f1_c01_event_rows_visible.txt`; row 0 detail: CmdBarrier 0.474 µs, start
  24,640.619 µs, "Launched from Queue index 1".
- Harness record: 23.514 s / 227 frames = **103.6 ms/frame**; 0 fallbacks; warmup ≡ profiled
  bit-identical within session.

### F4 `full_graph` (class D — no trace)

- Harness records (4 attempts): profiled generations **9.15–9.71 s / 227 frames =
  40.3–42.8 ms/frame, 227 replays, 0 fallbacks**, warmup ≡ profiled bit-identical.
- Informal same-session wall pairs: **F4/F1 = 2.571×**, **B1/F4 = 2.98×** — single pairs, in
  a drifted, peak-clock-forced session. See correction 5.
- **GPU trace: still UNAVAILABLE.** The earlier explanation ("giant per-frame graph; the
  window never closes") is **withdrawn**: R2-03 showed that graphs up to 32,768 nodes —
  including ≈50 ms replays matching F4 — capture normally. The F4 sessions failed because
  the capture **armed at or after the end of a 9.15 s dispatch phase**, not because of graph
  size. See `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md`.

## R2 large-graph result (model independent)

19/22 sessions captured dispatch windows on HIP graphs of 7…32,768 kernel nodes, window/node
ratios 0.03…2.0, SQTT `default`/`high`/`maximum`, with/without per-replay synchronisation.
The 3 failures are the deliberate arm-timing controls. **Graph size is not the trigger; the
effective capture arm is `client_init + delay`, measured ≈15 s later than `CLI_start +
delay`.** Full data: `r2/logs/capture_matrix.jsonl`.

## Answers to the scientific questions (revised)

1. **Are F1 and F4 dispatch sequences identical?** — **Unproven.** Class A shows replay
   preserves dispatches for a probe graph. Class B shows F1's real kernel mix. F4's real
   sequence was never captured (class D).
2. **Does graph replay still execute real compute?** — **Yes** (class A: per-kernel
   identity/counts inside `hipGraphLaunch`; class B: 227 replays / 227 frames / 0
   fallbacks).
3. **Inter-dispatch gaps** — probe: idle 80.39 % → 41.85 % (class A); real F1 window:
   35.40 % (class B). These are three different measurements and must not be chained.
4. **GPU execution density** — probe window GPU time 31.53 ms → 10.78 ms for the same probe
   work (class A). Not a model measurement.
5. **Kernel durations** — sampled rows only (row-0 CmdBarrier 0.474 µs); no export path in
   RGP 2.7. No per-kernel CSV is fabricated.
6. **Wavefront occupancy** — rendered by RGP for every capture (figures 34A/34B); numeric
   export unavailable in RGP 2.7.
7. **Kernels per frame** — ≈7,500/frame is a **partial-window order-of-magnitude estimate**
   (see correction 4), not an exact count.
8. **2.9536× decomposition** — sealed CPU-side evidence (class C): B1 30,115 ATen
   events/frame → F4 227 + 1 replay. GPU side (classes A/B) is consistent with removal of
   host submission gaps, but does **not** establish that host overhead is the sole
   contributor (correction 6).