# R3-06 — Hardware Acceleration Attribution

**Experiment:** `QTT-GRAPH-1.2-R3` · **Data:** `attribution/GPU_TIME_BREAKDOWN.csv`, `attribution/ACCELERATION_ATTRIBUTION.csv`,
`attribution/CRITICAL_PATH.json`, `ablation/ABLATION_EXPERIMENTS.csv`, `benchmarks/GPU_ENGINE_UTILIZATION.csv`

---

## 1. What was measured, and with what

| Instrument | What it yields | Clock domain |
|---|---|---|
| CUDA events recorded **immediately before and after** each frame's GPU work is enqueued | `gpu_span[k]`: GPU-observed span of frame k (kernels + any intra-frame wait for the host) | GPU timestamp counter |
| CUDA events recorded around `CUDAGraph.replay()` in isolation | duration of **one whole F4 frame's kernel execution** (8,308 nodes) | GPU timestamp counter |
| `perf_counter` at the same frame boundaries | `host_ms[k]`: submission cadence | host clock |
| Windows `\GPU Engine(*)\Utilization Percentage` (1 s) | driver-reported engine busy percentage | driver counter |
| Formal benchmark (R3-04) | wall time per generation | host clock |

Definitions used below, stated exactly:

* **GPU-observed span** = the interval during which the GPU had work for that frame outstanding. It is *not* the union of kernel durations; kernel-level intervals are not available on this toolchain (R3-03).
* **Kernel time** = 41.541 ms per frame, measured as the median duration of one F4 graph replay. Because the replay is the entire frame (8,205 kernel + 103 memcpy nodes) and every backend runs the same kernels (bit-identical output), this is the per-frame kernel execution time for **all** backends.
* **Intra-frame stall** = GPU-observed span − kernel time: time inside the frame during which the GPU had nothing to run because the next kernel had not been enqueued yet.

## 2. GPU time breakdown (steady state, 227 frames)

| Mode | wall / frame | GPU-observed span / frame | inter-frame gap | intra-frame stall | kernel share of span | kernel share of wall |
|---|---|---|---|---|---|---|
| **B1** | 99.8 ms | **96.67 ms** | 2.15 ms | **55.13 ms** | **43.0 %** | 41.6 % |
| **F2** | 54.4 ms | 51.76 ms | 1.67 ms | 10.22 ms | 80.3 % | 76.4 % |
| **F4** | 45.0 ms | **40.93 ms** | 3.40 ms | **≈0 ms** (−0.61 ± 1.5 %) | **100 %** | **92.4 %** |
| F1 | 86.5 ms | — | — | — | — | (measurement not usable, see §7) |

Kernel execution itself is **identical in every mode** (41.5 ms/frame): the graphs do not make any kernel faster. What changes is that in B1 the GPU spends **55 ms of every 100 ms frame waiting for the host to submit the next kernel**, and in F4 it spends essentially none.

## 3. CPU / runtime side

| Mode | ATen calls per frame (profiler-instrumented, relative) | relation |
|---|---|---|
| B1 | 31,367 | 1.0× |
| F1 | 30,723 | 1.0× |
| F3 | — (not profiled) | — |
| F2 | 9,885 | 3.2× fewer than B1 |
| **F4** | **1,497** | **20.9× fewer than B1** |

(Profiler-instrumented counts are inflated by the profiler itself; only the ratio is used. The absolute CPU time
from that instrument is not used anywhere.)

This is the mechanism chain: **1,497 host-side ATen calls per frame instead of 31,367** → the host keeps ahead of
the GPU *within* a frame → the 8,205 kernels of the frame execute back-to-back → the GPU-observed span falls from
96.7 ms to 40.9 ms.

**Independent confirmation from the driver counter** (not derived from CUDA events):

| Mode | mean engine utilisation (3 processes) | p95 | max |
|---|---|---|---|
| B1 | 38.3 / 39.1 / 38.8 % | ~43 % | ~46 % |
| F1 | 43.6 / 43.1 / 43.7 % | ~50 % | ~53 % |
| F2 | 64.4 / 63.9 / 64.3 % | ~77 % | ~79 % |
| **F4** | **76.7 / 76.3 / 76.7 %** | **~94 %** | **~96 %** |

## 4. Attribution model (exclusive, reconciled)

Identity used: `wall(B1) − wall(X) = [span(B1) − span(X)] × frames + [gap(B1) − gap(X)] × frames + residual`,
where span is the GPU-observed per-frame span (which already contains the kernel time) and gap is the
inter-frame idle. Kernel time cancels because it is identical, so no time is counted twice.

| From → To | Wall saved | from GPU-observed span | from inter-frame gap | residual | Explained | Unexplained |
|---|---|---|---|---|---|---|
| B1 → F2 | **10.534 s** | 10.194 s | 0.109 s | 0.231 s | 97.8 % | **2.2 %** |
| **B1 → F4** | **12.673 s** | **12.653 s** | −0.283 s | 0.303 s | 97.6 % | **2.4 %** |

The residual (0.30 s over 227 frames, 1.3 ms/frame) is the part of the saving that the frame-boundary events
cannot see: prefill, the speech-tokenizer decode, process teardown and clock drift between the two runs.
It is reported, not redistributed.

### 4.1 Mechanism table (the mission's required structure)

| Acceleration mechanism | Saved time | Contribution | Evidence | Confidence |
|---|---:|---:|---|---|
| GPU intra-frame submission stalls removed (kernel gaps closed) | **12.653 s** | **99.8 % of the explained 12.673 s** | CUDA-event span per frame: 96.67 → 40.93 ms | **A** |
| Kernel execution improvement | **0.000 s** | 0 % | replay duration 41.541 ms = the same kernels; span in F4 ≥ kernel time | **A** |
| Inter-frame (cross-frame) synchronization/overlap | **−0.283 s** | −2.2 % | sync-every-frame ablation: 10.286 s vs 10.210 s baseline (no change) | **A** |
| CPU submission reduction (upstream cause, not an additive term) | — | — | 31,367 → 1,497 ATen calls per frame | **A** |
| Other (prefill, decode, teardown) | 0.303 s | 2.4 % | residual of the wall-time reconciliation | **B** |
| **Unexplained residual** | 0.303 s | **2.4 %** | reported as is | — |

**Note on non-additivity:** "CPU submission reduction" is the *cause* of "GPU stalls removed"; they are the same
microseconds and must not be summed. It is listed as an explanatory mechanism, not as a time term.

## 5. Single-factor ablations (mission §9.4)

| ID | Factor changed | Result | Interpretation |
|---|---|---|---|
| A | eager (B1) vs static-shape eager (F1) vs predictor graph (F2) vs fused graph (F4) | 22.646 → 19.642 → 12.343 → 10.210 s | monotone with how much of the frame is dispatched by the host |
| B | graph granularity: talker-only (F3) | **20.639 s (1.10×)** — *worse than F2, barely better than F1* | the talker step is not where the dispatches are; capturing it alone buys almost nothing, so the win is **not** "graph magic" but the removal of a specific dispatch bottleneck |
| C | synchronise after every replay (F4) | 10.286 s (2.202×) vs 10.210 s (2.218×) | adding a per-frame host sync changes nothing: frames were already serialised by the D2H token readback, so the gain is **not** cross-frame pipelining |
| C' | synchronise every 10 replays (F4) | 10.155 s | same conclusion |
| D | host submission frequency | proxied by A/B: F2 (3.2× fewer ATen calls) → 1.83×, F4 (20.9× fewer) → 2.22× | the dose–response follows the dispatch count, not the graph count |
| E | graph init cost vs repeated execution | 0.529 s capture; 54.8 ms/frame saved; **break-even ≈ 9.7 frames (0.78 s of audio)** | see R3-07 |

All ablation runs reproduced the reference codes hash — no ablation achieved its change by altering the
computation.

## 6. Critical path of one frame

```
B1 frame (99.8 ms)                         F4 frame (45.0 ms)
+--------------------------------+         +-------------------------+
| kernel work        41.5 ms     |         | kernel work   40.9 ms   |
| host-submission stalls 55.1 ms |         | stalls ~0               |
| inter-frame gap     2.2 ms     |         | sampling/readback 4.1ms |
+--------------------------------+         +-------------------------+
```

The critical path in B1 is the submission of the frame's 8,205 dispatches through the Python/ATen/HIP stack; in
F4 it is the GPU itself.

## 7. Known weaknesses of this analysis (stated)

1. **F1's per-frame CUDA-event measurement is not usable.** The `step_eager` bracket does not enclose the
   predictor work that runs before it in the same call, so its span (0.67 ms) is inconsistent with its wall time
   (86.5 ms). F1 is therefore excluded from the span/gap analysis and from Figures 2–5; it remains fully valid in
   the wall-time benchmark.
2. **No kernel-level union.** "GPU-observed span" is not "GPU active time union": if two queues overlapped
   kernels, the span would still be correct but the *union* would be smaller. This workload is single-queue
   (HIP default stream, one graph), so the distinction is expected to be small — but it is not measured.
3. **The 41.541 ms kernel-time lower bound** comes from a separately-built graph through the same code path
   (`r3_structure.py graphnodes`), not from the profile of the exact run. The agreement with the in-run F4
   span (40.93 ms, −1.5 %) is the check that this is sound.
4. **Clock effects are uncontrolled**: GPU clocks cannot be read on this host, so all comparisons rely on the
   interleaved execution order and the fact that the four modes were measured in the same session.

## 8. Verdict

| Gate | Verdict |
|---|---|
| G06 GPU time breakdown | **PASS at frame granularity** (span / gap / stall / kernel share); kernel-level union NOT_AVAILABLE |
| G07 CPU runtime analysis | **PASS** (ATen call counts per frame, profiler-instrumented, ratio only) |
| G08 hardware attribution | **PASS** — 97.6 % of the B1→F4 saving explained by measured GPU stall removal; kernel time unchanged; 2.4 % residual reported |
| G09 ablation | **PASS** — granularity (F3), sync frequency (C/C'), and dose–response executed, all bit-exact |
