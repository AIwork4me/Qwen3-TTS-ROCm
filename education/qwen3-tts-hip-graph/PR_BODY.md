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
   - Per-frame host→GPU launch records (direct measurement): official ≈**29,140/frame** →
     F4 ≈**223/frame + 1 graph replay**; F1 (same computation, no graph) ≈28,962/frame — the
     F1↔F4 control isolates the pure graph benefit.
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

- 27 publication figures (SVG+PNG; core figures also landscape 16:9 / portrait 9:16) with a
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
