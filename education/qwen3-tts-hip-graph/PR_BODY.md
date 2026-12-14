## QTT-GRAPH-1.1-PUB — Publication-grade education pack (Draft PR)

Branch: `research/qtt-graph-1.1-publication-evidence` — adds ONLY `education/qwen3-tts-hip-graph/`
(148 files, ≈29 MB). No changes to any sealed research tree. **No new performance-optimization
claims; the PR #6 sealed conclusions (2.9536× primary, 60/60 bit-exact) are reused unchanged.**

### Purpose

Complete, publication-ready evidence pack for the technical article
《如何利用 HIP Graph 实现 Qwen3-TTS 约 3 倍严格无损加速》 (AMD ROCm community / WeChat /
video course). Article authors can take every figure, number, snippet and caption directly
from `education/qwen3-tts-hip-graph/` without reading the research process documents.

### Reused sealed research (read-only)

- `research/QTT-GRAPH-1.1-S/` formal matrix (5 processes × 3 seeds × 4 scenarios; 2.9536×
  primary geomean; 60/60 bit-exact), ablation ladder, capacity boundary, RNG/fallback proofs.
- `research/QTT-GRAPH-1.0/` kernel/graph cost microbenchmarks, semantic execution traces,
  raw formal records (`benchmark/h2h_*_q0..q4.json`) and the 120 formal WAVs (all locally
  SHA256-verified this round; hashes recorded in the formal records).

### New real measurements (this round, independently archived)

1. **Profiler capability probe** — torch.profiler works (CPU ops + host→GPU launch records),
   but Kineto HIP **GPU kernel timeline is NOT supported** on this Windows ROCm stack
   (no roctracer/rocprofiler in torch/lib; probe JSON recorded). `PROFILER_CAPABILITY_REPORT.md`.
2. **Real CPU traces (B1/F1/F2/F4)** on the frozen vd_short seed-101 workload, stable decode
   window (frames 30–39) + a cap-1024 capture-in-run trace; 5 chrome traces (gzip JSON,
   Perfetto-importable) under `profiling/raw/`.
   - FINAL precision review (P00): the traces contain **no HIP runtime API events**; the
     cpu_to_cuda records are kineto flow-start links (unique flow ids) that also pair pure
     host-metadata ops — they are NOT kernel-launch-API counts. Corrected headline:
     official ≈**30,115 aten operator events/frame** → F4 ≈**227 events/frame + exactly
     1 graph replay/frame** (replay proven by duration-carrying X records in the window
     AND the runtime counter: 217 replays = 217 frames per generation); F1 (same
     computation, no graph) ≈29,453 events/frame — the F1↔F4 control isolates the pure
     graph benefit. Legacy v1 numbers (29,140/28,962/8,421/223) kept in
     `trace_taxonomies.json` with the definitional difference documented.
   - Two real ts/dur CPU event timelines (fig28/fig29) added; instrumented-clock caveat
     attached (structure only, never a speedup argument).
   - Integrity: **all 4 profiled runs bit-exact** vs the formal q0 records (codes/PCM SHA256).
   - Recorded caveat: ~6× profiler wall overhead (counts valid; durations not comparable).
3. **Representative pair arrays + demo audio** — fresh official+F4 runs (vd_short, seed 101,
   natural EOS): codec tokens, native PCM (original dtypes) and WAVs are byte-identical
   between the two backends **and** byte-identical to the formal q0 records
   (`a31d33dd…` WAV hash match). Independent disk recheck: `data/pcm_difference.json`
   verdict BIT_EXACT (0 mismatched samples).
4. **Runnable demos verified on the real GPU**: minimal HIP-graph teaching example
   (1.54–1.63× on ~300 micro-ops) and the production `qtt_runtime.graph_backend` demo
   (selects `rocm_graph` on gfx1100). Logs included.

### Asset counts

- 29 publication figures (27 core + 2 CPU event timelines; SVG+PNG; core figures also
  landscape 16:9 / portrait 9:16) with a
  full manifest (evidence class, source, bilingual captions, limitations) — `FIGURE_MANIFEST.json`.
- 5 real traces + extracted per-frame CSVs + phase/frame breakdown JSON.
- 12 data tables (formal performance, 60-pair bit-exact matrix, ablation, operators, graph
  costs, memory, break-even, long-form, verified scope, pcm difference…).
- 2 real demo WAVs + production-API demo + native arrays (4 × .npy).
- 6 source snippets with line numbers + source reference map + 4 runnable example scripts.
- Animation data (2 JSONs, provenance envelopes on every measured field).
- Article guide (per chapter) + C01–C16 claim-evidence matrix + statement discipline.

### Known toolchain limitations (documented, not hidden)

- GPU kernel timeline unavailable on this stack → timeline figures are explicitly CPU
  timelines; GPU kernel count (≈7,700/frame) remains an estimate; graph node counts not
  exportable (`CUDAGraph.debug_dump` failure recorded in PR #6 evidence) — unchanged.
- Desktop screenshots omitted deliberately (would expose private session content); real
  terminal logs + commands + scripts provided instead (mission-approved fallback).

### Governance

- Draft PR; main is never merged automatically; no force-push; git transport blocked on this
  network → published via the repo's proven REST-API path (blobs → tree on remote main
  `a735a3b` → commit → ref), same mechanism as PRs #4/#5/#6.
- `SHA256SUMS` (142 files) + `EXPERIMENT_LEDGER.jsonl` (append-only) + `ACCEPTANCE_MATRIX.md`
  included; `validate_assets.py` PASS (renders, sealed numbers, no weights/secrets).

### FINAL precision review (QTT-GRAPH-1.1-PUB-FINAL, 2026-12-14)

- Event taxonomy corrected at the extraction layer (P00 above); per-frame statistics use
  fully-determined windows only (9 of 10; the last window's end is extrapolated and kept
  as a labelled sensitivity row).
- Replay count corrected to exactly 1/frame at the extraction layer (was mis-reported as
  2.0 by counting the annotation record and its flow twin separately).
- Arrays/audio re-verified byte-for-byte: 416,640 PCM samples (217×1920 @ 24 kHz, 17.36 s),
  0 token/PCM mismatches, hashes equal to the formal q0 records.
- Formal vs demonstration performance explicitly separated everywhere: formal vd_short
  24.850→8.260 s (2.958×), this round's single-session demo 16.852→8.653 s (1.9475×,
  uncontrolled, reproducibility-only), formal geomean 2.9536×; realtime factors quoted
  per scenario (official 0.658–0.676 → graph 1.957–1.980; base_tech warm vs all-records
  both reported).
- Claim audit applied across README / evidence guide / claim matrix / capability report /
  figure manifest / acceptance matrix / animation data / this PR body: GPU kernel timeline
  not obtained; flow events ≠ launch API calls; ~7,700 kernels/frame remains the historical
  estimate; graph node counts unavailable; per-frame replay = 1 (runtime-counter backed);
  the F1/F4 ablation supports a large execution-mechanism benefit; the CPU traces alone do
  not prove the GPU kernel count is unchanged, nor do they quantify the gain as pure host
  launch overhead; formal results remain 2.9536× and 60/60 bit-exact.
