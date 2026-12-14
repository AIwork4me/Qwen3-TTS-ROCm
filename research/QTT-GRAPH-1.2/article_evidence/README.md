# Article Evidence Package — QTT-GRAPH-1.2 / R3-09

Title of the proposed article: **Why HIP Graph Accelerates Qwen3-TTS on AMD GPUs: A Hardware-Level Investigation**

Every figure exists as `<name>.svg`, `<name>.png` and `<name>.caption.json` (caption + data sources +
experiment id + hardware/software). The plotting script is `scripts/r3_figures.py`; the data behind every figure is a
CSV/JSON in this pack.

| Figure | File | What it shows | Data source | Status |
|---|---|---|---|---|
| 1 | `fig1_end_to_end` | generation time per mode, median + 95 % CI, speed-up | `benchmarks/B1_F1_F2_F4_STATISTICS.json` | **measured** |
| 2 | `fig2_gpu_frame_timeline` | per-frame GPU-observed span, first 60 frames | `benchmarks/timeline/*_t2.json` | **measured (frame-level)**; kernel-level NOT_AVAILABLE |
| 3 | `fig3_frame_gap_distribution` | distribution of GPU span and host interval per frame | same | **measured (frame-level)** |
| 4 | `fig4_cpu_vs_gpu` | host submission cadence vs GPU span, frame-aligned | same | **measured**, frame-aligned only (no sub-frame clock alignment claimed) |
| 5 | `fig5_gpu_busy_ratio` | GPU span / wall per mode (frame-level busy ratio) | same | **measured**; not the hardware busy counter (see `benchmarks/GPU_ENGINE_UTILIZATION.csv` for that) |
| 6 | `fig6_acceleration_attribution` | exclusive critical-path decomposition B1→F4 | `attribution/ACCELERATION_ATTRIBUTION.csv` | **measured**, 2.4 % residual |
| 7a | `fig7a_f4_graph_structure` | node inventory of one F4 replay (8,308 nodes) | `kernel_sequence/graph_nodes_f4.json` | **measured** (hipGraphGetNodes) |
| 7b | `fig7b_breakeven` | break-even of the graph capture cost | `attribution/CRITICAL_PATH.json` + benchmark stats | **measured** |
| 8 | `fig8_capture_timing` | corrected capture timing on the real F4 generation | `capture/F4_PROFILE_INDEX.json` | **measured** |

## What the figures must NOT be used to claim

* Fig 2/3/4/5 are **frame-level**; they do not show individual kernel bars. A kernel-level Gantt chart
  requires the RGP GUI export (R3-03) and is **not** in this package.
* Fig 5 is *not* the hardware GPU-busy counter; the driver counter (38 % → 77 %) is a separate, independent
  dataset in `benchmarks/GPU_ENGINE_UTILIZATION.csv` and should be quoted as such.
* Fig 1/6 are for the **current** 227-frame reference only. They must never be mixed with the historical
  217-frame numbers (27.3 / 23.5 / ≈21 / 9.15 s), which were measured in a different environment state.

## Suggested figure order for the article

1. Fig 1 (the result), 2. Fig 2 + Fig 5 (the mechanism), 3. Fig 6 (the attribution), 4. Fig 3 + Fig 4
(the detail), 5. Fig 7a + 7b (structure and economics), 6. Fig 8 (the tooling story).
