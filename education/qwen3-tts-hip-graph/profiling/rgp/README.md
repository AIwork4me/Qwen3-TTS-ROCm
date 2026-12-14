# profiling/rgp — Native Windows GPU Kernel Timeline via AMD Radeon GPU Profiler

Mission **QTT-GRAPH-1.1-RGP** deliverables (2026-12-14). This directory extends the
PR #7 education pack with **hardware-level GPU profiling evidence** for the Qwen3-TTS
HIP-graph acceleration line (PR #6: 2.9536× strict lossless, 60/60 bit-exact — sealed,
untouched by this mission).

## Headline answers

1. **Windows Native HIP profiling works** with the official AMD Radeon Developer Tool
   Suite (RGP v2.7.1.13) — no driver change, no admin. The earlier Kineto limitation
   does not extend to RGP.
2. **HIP Graph replay internals are captured**: every kernel executed inside
   `hipGraphLaunch` appears in RGP with full `at::native::…` identity, count-identical
   to the eager submission of the same computation (±3 boundary kernels).
3. **Real-model captures** (B1/F1/F2, 6000-dispatch windows inside seed-101 decode,
   trigger aimed at codec frame ≈30) are included as STRUCTURE-ONLY evidence: a GPU
   driver timeout (TDR) at 12:42 put the box into a deterministic post-TDR state where
   generations differ from the frozen reference (disclosed in ENVIRONMENT.md); the GPU
   structure/timing evidence is real, the workload content is not the sealed generation.
4. **F4 (full-graph) real-model trace is unavailable** on this toolchain: dispatch-mode
   windows never close on the ~7,000+-node per-frame graph (3000/500-op attempts), and
   frame-mode hangs the CLI. Full repro chain: RGP_CAPABILITY_REPORT.md. F4 runtime
   records (227 replays, 0 fallbacks, 2.57–2.98× same-session paired ratios) cover the
   mechanism side.
5. **The acceleration mechanism is confirmed from the GPU side**: eager windows show
   GPU idle 80.39% (probe) / 35.40% (real decode) with count-identical kernels; replay
   removes host-submission gaps (~3× denser GPU time on the probe; same-session paired
   wall ratios 2.57–2.98× bracketing the sealed 2.9536×).

## Directory

```
RGP_CAPABILITY_REPORT.md   toolchain qualification + capability proofs + F4 failure repro
GPU_PROFILING_REPORT.md    per-backend findings + the 8 scientific answers
ENVIRONMENT.md             sealed platform + incidents (TDR, drift, crashes)
ACCEPTANCE_MATRIX.md       RGP00–RGP07 gate-by-gate outcomes
CAPTURE_MANIFEST.json      machine-readable capture index (sizes, hashes, labels)
REPRODUCE.md               exact commands to redo everything (no admin)
SHA256SUMS                 hashes of the 5 raw .rgp traces
raw/                       CLI logs + target logs per session (small text evidence)
data/                      per-session harness records (JSON), UIA extractions, probe stats
screenshots/               real RGP GUI evidence (annotated in figures/)
figures/                   Figures 30–36 (+ FIGURE_MANIFEST_RGP.json)
scripts/                   probe, capture drivers, harness, UIA extractors, figure/publish scripts
```

The raw .rgp traces (28–263 MB) are **not** in git: they are assets of the draft
release `qtt-rgp-profiles-evidence` in this repository, with hashes in `SHA256SUMS`.

## Formal-status disclaimer

Nothing in this directory changes the sealed PR #6/#7 results (2.9536×, 60/60). The
STRUCTURE-ONLY captures must be re-taken after the pending environment repair (driver
device restart or reboot — admin approval pending) to serve as formal bit-exact
profiling evidence.
