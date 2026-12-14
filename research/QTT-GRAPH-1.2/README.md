# QTT-GRAPH-1.2 — Real Model GPU Timeline, Hardware Acceleration Attribution & Scientific Closure

Experiment ID: `QTT-GRAPH-1.2-R3` · host: Windows 11 / AMD Radeon RX 7900 XTX (gfx1100) / HIP 7.14.60850 /
PyTorch 2.12.0+rocm7.14.1 / Qwen3-TTS-12Hz-1.7B-VoiceDesign · RGP 2.7.1.13

This directory is the complete evidence pack of the R3 mission. Every number in every report is
produced by a file in this tree; nothing is estimated unless the file says `inferred` and explains how.

## Layout

| Path | Content |
|---|---|
| `environment/` | environment fingerprint, git state/diff/bundle captured before any measurement |
| `reference/` | R3-01: current-reference manifest, 13-run equivalence, frame-level comparison, per-run JSON + codes |
| `capture/` | R3-02/03: capture controller, attempt ledger, raw `.rgp` traces, F4 profile index + ROI timeline |
| `benchmarks/` | R3-04: raw benchmark rows, statistics, per-frame hardware timelines |
| `kernel_sequence/` | R3-05: F4 graph node structure, CPU op counts, RGP container inventories |
| `attribution/` | R3-06: GPU time breakdown, attribution, ablations, residual analysis |
| `transferability/` | R3-07: transferability and break-even analysis |
| `amd_toolchain/` | R3-08: the AMD toolchain reproducer |
| `article_evidence/` | R3-09: figures (SVG + PNG + CSV/JSON + captions) |
| `reports/` | R3-00 … R3-10 reports and the SHA256 manifest |
| `scripts/` | every script that produced the evidence (re-runnable) |
| `tests/` | CPU-only tests asserting the evidence is internally consistent |

## Reproduce

```
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_ref_run.py --backend official --tag my1 --dump
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_capture_driver.py --tag mycap --variant B \
    --mode barrier --arm-at-s 5 --window 2000 --sqtt high
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_bench.py --backend full_graph --tag p1 --reps 5
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_frame_timeline.py --backend full_graph --tag t1
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_stats.py
.venv/Scripts/python.exe research/QTT-GRAPH-1.2/scripts/r3_figures.py
```

## The one-sentence result

On this host, in the current environment, the fused HIP-graph backend (F4) generates the frozen
227-frame reference **2.2–2.4× faster than the untouched official path (B1)** with **bit-identical
output**, and the measured cause is **the elimination of host-submission stalls between GPU kernels**
(kernel execution time itself does not improve) — see `reports/R3_06_HARDWARE_ACCELERATION_ATTRIBUTION.md`.

## Honest limits

* Kernel-level timestamps could **not** be extracted from the RGP capture: RGP 2.7.1.13 has no
  headless export and its GUI could not load the 193 MB trace on this host. Raw traces and the exact
  manual step are delivered; see `reports/F4_PROFILE_VALIDATION.md`.
* GPU core clock / temperature / board power are not exposed by any interface on this host and are
  recorded as `NOT_AVAILABLE`; GPU busy is measured from CUDA events at frame level.
* The historical 217-frame reference (codes `6fdf7831…`) was not recovered and is **not** part of
  this mission's acceptance; it is kept frozen and untouched.
