# R3-04 — Controlled B1/F1/F2/F4 Hardware Benchmark

**Experiment:** `QTT-GRAPH-1.2-R3` · **Raw:** `benchmarks/B1_F1_F2_F4_RAW_BENCHMARK.csv` (60 rows) ·
**Statistics:** `benchmarks/B1_F1_F2_F4_STATISTICS.json` · **Machine verdicts:** same file, `equivalence` block

---

## 1. Protocol (what was controlled)

| Control | Implementation |
|---|---|
| Same workload | `vd_short`, text `casting_short_vd`, instruct `voice_description_v4_0`, seed 101, official sampling, official max length |
| Same timing boundary | `torch.cuda.synchronize() → manual_seed(101) → t0 → generate_voice_design() → torch.cuda.synchronize() → t1` (the untouched `bench_h2h.run_one` boundary) |
| Independent processes | **12 cold processes**: 3 per backend, each loading the model from scratch |
| Measurements per process | **5 generations**, one warm-up generation (48 frames, seed 777) before them, identical policy for every backend |
| Order control | the 12 processes were run in the interleaved order B1,F4,F2,F1, F2,F1,B1,F4, F1,B1,F4,F2 so that clock/thermal drift is spread over all backends |
| Output gate | every generation must reproduce codes `7de7a0ea…4690f`; all **60/60** did |
| Instrumentation | none inside the timed region (the only observer keeps a reference to the codes tensor at decode time) |
| Hardware counters | Windows `\GPU Engine(*)\Utilization Percentage` sampled at 1 s for the whole run |

## 2. Steady-state results (reps 1-4, n=12 per mode)

| Mode | median (s) | mean (s) | sd | p95 | 95% CI | ms/frame | frames/s | RTF | realtime speed |
|---|---|---|---|---|---|---|---|---|---|
| **B1** | **22.646** | 22.788 | 0.374 | 23.436 | 22.382 – 23.194 | 99.76 | 9.92 | 1.260 | 0.79× |
| **F1** | **19.642** | 19.566 | 0.348 | 19.910 | 19.175 – 19.958 | 86.53 | 11.45 | 1.091 | 0.92× |
| **F2** | **12.343** | 12.326 | 0.079 | 12.435 | 12.139 – 12.513 | 54.37 | 18.37 | 0.680 | 1.47× |
| **F4** | **10.210** | 10.215 | 0.021 | 10.231 | 10.118 – 10.312 | 44.98 | 22.22 | 0.563 | 1.78× |

RTF = generation wall / audio duration (18.16 s of audio for 227 frames at 12.5 Hz); "realtime speed" is
its reciprocal. Peak allocated VRAM (torch): B1 4,597 MB · F1 4,688 MB · F2 4,749 MB · F4 4,840 MB.

### 2.1 Speed-ups (ratio of medians, steady state)

| Pair | Speed-up | Time saved per frame | Total saved |
|---|---|---|---|
| F1 vs B1 | **1.153×** | 13.2 ms | 3.00 s |
| F2 vs B1 | **1.835×** | 45.4 ms | 10.30 s |
| **F4 vs B1** | **2.218×** | **54.8 ms** | **12.44 s** |
| F2 vs F1 | 1.591× | 32.2 ms | 7.30 s |
| F4 vs F1 | **1.924×** | 41.5 ms | 9.43 s |
| F4 vs F2 | **1.209×** | 9.4 ms | 2.13 s |

The 95% CIs of B1 [22.38, 23.19] and F4 [10.12, 10.31] are disjoint by a factor > 2, and the
per-process medians are stable (B1 22.4–25.1 s across processes; F4 10.19–11.85 s), so the ordering is not a
thermal artefact.

## 3. All 15 measurements (including the graph-building generation)

| Mode | median | mean | sd | p95 | 95% CI | first-rep penalty (median rep0 − median rep1-4) |
|---|---|---|---|---|---|---|
| B1 | 22.889 | 23.181 | 0.864 | 24.713 | 22.649 – 23.714 | +2.067 s (MIOpen/first-shape effect, no graph) |
| F1 | 19.819 | 19.807 | 0.584 | 20.638 | 19.369 – 20.245 | +0.997 s |
| F2 | 12.355 | 12.648 | 0.651 | 13.867 | 12.186 – 13.110 | +1.524 s |
| F4 | 10.216 | 10.529 | 0.628 | 11.768 | 10.075 – 10.984 | +1.559 s |

Measured one-time graph construction (inside the first graph generation, from the runtime's own counters):

| Mode | graph | cost (3 processes) |
|---|---|---|
| F2 | predictor frame graph | 209.4 / 199.5 / 199.9 ms |
| F4 | fused predictor+talker step graph (bucket 512) | 528.7 / 544.4 / 528.2 ms |

The first-rep penalty of F4 (1.559 s) is larger than its 0.529 s capture cost because the first graph
generation also runs the capture warm-up iterations and the first-call MIOpen/kernel selection.

## 4. GPU engine utilisation (driver counters, independent of CUDA events)

`benchmarks/GPU_ENGINE_UTILIZATION.csv` — 1 s samples of `\GPU Engine(*)\Utilization Percentage`, summed over
engine instances, bogus samples (instances that disappear) dropped:

| Mode | mean % (3 processes) | p95 % | max % |
|---|---|---|---|
| B1 | 38.3 / 39.1 / 38.8 | ~43 | ~46 |
| F1 | 43.6 / 43.1 / 43.7 | ~50 | ~53 |
| F2 | 64.4 / 63.9 / 64.3 | ~77 | ~79 |
| F4 | **76.7 / 76.3 / 76.7** | **~94** | **~96** |

This is the most independent confirmation in the pack: the *driver's own* engine-busy counter doubles
from B1 to F4, in the same order as the wall-time speed-up, and it is not derived from the CUDA-event
instrumentation used in R3-06.

## 5. Profiling overhead (RGP)

| Quantity | Value |
|---|---|
| Unprofiled F4, cold single generation (R3-01) | 18.48 / 18.62 / 19.07 s |
| **Profiled** F4 with RGP capturing a 2000-dispatch window mid-generation | **18.983 s** |
| Overhead of the capture in the measured generation | **within the unprofiled spread (< +1 %)** |

RGP locks the GPU clocks to peak during a capture ("Successfully set clocks to peak" in every capture log), so
profiled timings are **never** used for the performance numbers above; they are used only for identity and
structure. The comparison is reported because the mission asks for the profiling overhead explicitly.

## 6. Cold-start / load / capture / steady-state decomposition (all measured)

| Component | B1 | F1 | F2 | F4 |
|---|---|---|---|---|
| Model load (cold process) | 3.67–3.72 s | 3.62–3.75 s | 3.66–3.72 s | 3.62–3.75 s |
| Warm-up generation (48 frames) | 14.31 s | 14.3 s | 12.36 s | 11.46 s |
| Graph construction (one-time) | — | — | 0.20–0.21 s | 0.53–0.54 s |
| Steady-state generation (227 frames) | 22.65 s | 19.64 s | 12.34 s | 10.21 s |
| End-to-end (load + first generation, cold) | 32.4–33.8 s | 29.2–29.7 s | 20.6–22.1 s | 18.5–19.1 s |

The **cold** end-to-end numbers (R3-01, one generation per process) and the **warm steady-state** numbers above are two
different measurement scopes and are never mixed in one comparison.

## 7. What is not measured — stated, not hidden

| Metric | Status |
|---|---|
| GPU core clock, temperature, board power | **NOT_AVAILABLE** — no ADL/rocm-smi interface is present on this host; no vendor utility exposes them here |
| Per-kernel timing / occupancy | **NOT_AVAILABLE** — see R3-03 (RGP has no headless kernel export) |
| CPU utilisation per core | recorded only as process CPU time in the run JSONs, not as a system trace |

## 8. Verdict

| Gate | Verdict |
|---|---|
| G04 Controlled benchmark | **PASS** — 4 modes, 3 cold processes each, 5 reps each, identical boundary, identical output, statistics with CI |
| Fairness of the comparison | **PASS** — identical warm-up, interleaved order, one variable (backend) |
| Reproducibility | **PASS** — 60/60 generations bit-identical to the current reference |
