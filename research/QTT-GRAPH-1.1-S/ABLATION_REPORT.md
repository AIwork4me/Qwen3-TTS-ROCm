# ABLATION_REPORT.md — QTS01 (QTT-GRAPH-1.1-S)

Question: where does the bit-exact speedup actually come from? Backends share the official
weights, BF16, official PyTorch ops and official sampling semantics; only the execution
mechanism differs.

## 1. The ablation ladder (fresh, this mission, one cold process per model)

Records: `evidence/qts01_ablation_voice-design.json` (7 backends × 2 scenarios × 2 seeds,
28 records), `evidence/qts01_ablation_base.json` (B1/F1/F4 × 2 scenarios × 2 seeds, 12 records).
Order interleaved seed→scenario→backend; 48-frame seed-777 warmup per backend (captures land
there); observer only on `speech_tokenizer.decode`. **Every record bit-exact (codes+PCM+frames+
sr+EOS) vs B1 of the same scenario+seed: `all_exact: true` in both files — including F1.**

Speedup = median over same-seed paired ratios (B1 wall / backend wall):

| Backend | Mechanism | vd_short | vd_tech | base_short | base_tech |
|---|---|---:|---:|---:|---:|
| F0 `lean_eager` | simplified loop, no graph | 0.99× | 1.01× | — | — |
| **F1 `static_eager` (NEW)** | StaticCache + device 4D mask + per-frame eager predictor, **no graph** | **1.18×** | **1.21×** | **1.19×** | **1.17×** |
| F2 `pred_graph` | predictor 15-step graph only | 2.19× | 2.21× | — | — |
| F3 `talker_graph` | talker step graph only | 1.17× | 1.19× | — | — |
| F4 `full_graph` | fused single graph, 1 replay/frame | **3.04×** | **3.05×** | **2.96×** | **2.93×** |
| F5 `hybrid` | per-request F2/F4 decision | 2.99× | 3.06× | — | — |

ms/frame (recorded-frame denominator; Base rows include ≈217 reference-prompt frames — wall-ratio
speedups unaffected): B1 121.5 / F0 122.6 / F1 102.8 / F3 104.2 / F2 55.4 / F4 39.9 / F5 40.7
(vd_short). Base: B1 60.3→84.9, F1 50.8→72.7, F4 20.4→29.0.

## 2. Mechanism attribution (mission §4)

1. **Host-loop simplification (B1→F0): ≈ 0–1%.** The official nested HF generate machinery is
   NOT the bottleneck once the fused-SDPA failure forces MATH kernels; a lean python loop with
   identical calls gains nothing. (Historical CTRL-lean rows in the 121-record formal dataset
   agree: 1.006–1.079×.)
2. **StaticCache + device-side 4D additive mask (F0→F1): ≈ 1.17–1.21×.** Replacing the growing
   DynamicCache + `masking_utils.eager_mask` host work per step with a fixed-capacity cache and
   a device-built mask buys ~15–20% — worthwhile but far from 3×.
3. **HIP Graph capture/replay (F1→F4): ≈ 2.55–2.60× additional** on the *identical*
   computation (same cache, same mask, same modules, same op order, same RNG draws — F1↔F4
   outputs are bit-identical). This is the dominant mechanism: it removes per-kernel host
   submission overhead (~7700 small kernels per frame, ~5 µs host cost each in eager) by
   replaying one pre-recorded launch sequence per frame.
4. **F2 (predictor graph only) 2.2×**: the predictor's 15-step nested generate is ~76–80% of the
   official frame time (historical profiling `evidence/r3/kernel_cost.json`), consistent with
   F2 capturing that share and leaving the talker step eager.
5. **F3 (talker graph only) ≈ F1**: talker-step graphing alone does not beat the StaticCache
   eager control — the remaining per-frame host cost is dominated by the eager predictor loop;
   F3's value only materialises fused with the predictor (F4).
6. **F5 ≈ F4 (within run-to-run noise, |Δ| ≤ 0.06×)** → per mission §4.4 F5 is
   **performance-equivalent**; F4 stays the headline result and F5 is a scheduling policy
   (saves capture cost for short requests), not a new acceleration algorithm.

## 3. F1 implementation note (minimal, no runtime rewrite)

`qtt/core.py`: backend `static_eager` runs `_loop`'s fused path — `TalkerStepRunner` with the
official-exact attention, `begin()` binding, bucket growth — but executes `step_eager()`
(the `step` body verbatim, predictor via `PredictorRunner.run_eager`, i.e. a fresh DynamicCache
per frame = official nested-generate semantics) instead of `graph.replay()`, and `_runner()`
skips `build()` (no capture, no graph pool). Counters: `stats["eager_frames"]`. Bit-exactness
of F1 vs B1 (this section) validates that the StaticCache+mask machinery itself is exact — so
the F1→F4 gap isolates *pure graph benefit*.

## 4. Historical cross-check

The gated 121-record formal dataset (`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`,
`benchmark/h2h_summary_v2.md`) on the same scenarios: F2 paired 2.248/2.264 (vd), 2.399/2.325
(base); F3 1.225/1.181; F4 3.128/3.152 (vd), 3.402/3.271 (base); F5 ≈ F4 — consistent with the
fresh ladder above (differences within process/noise variation; base_tech F4 2.93 here vs 3.271
historical reflects this ablation process's slower official runs, paired ratios self-correct).

## 5. Conclusion

The ~3× is real, bit-exact, and attributable: ≈1.2× from StaticCache+device-mask, ≈2.55× more
from HIP-graph replay of the identical computation; the fused single graph (F4) is the minimal
configuration that captures the whole per-frame launch train. No custom kernels, no attention
replacement, no precision change, no sampling change.
