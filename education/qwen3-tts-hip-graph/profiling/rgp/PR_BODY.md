# QTT-GRAPH-1.1-RGP (draft): Native Windows GPU kernel timeline via AMD Radeon GPU Profiler

**Dependency branch: based on PR #7 head `010c472` (`research/qtt-graph-1.1-publication-evidence`, unmerged).** Adds ONLY
`education/qwen3-tts-hip-graph/profiling/rgp/` (~40 files, docs + screenshots + extracted data + scripts). Raw `.rgp`
traces (28–263 MB) are **not** in git — they are assets of draft release `qtt-rgp-profiles-evidence`, hashes in
`profiling/rgp/SHA256SUMS`. PR #6 sealed results (2.9536×, 60/60) and PR #7 content are untouched.

## What this delivers

- **RGP00 toolchain qualification — PASS.** Official GPUOpen suite 2026-10-02-1872 (RGP v2.7.1.13), zip SHA256-verified,
  sealed driver 32.0.32029.2010 / torch 2.12.0+rocm7.14.1 unchanged, no admin. Key ops discovery: the CLI must run
  standalone (RDS or a running RGP GUI hold the DevDriver router → "Failed to create router").
- **RGP01 minimal probe — PASS.** Real GPU dispatch timelines captured for eager **and** HIP-graph workloads: HIP API
  identified, per-kernel Event statistics, per-event GPU timing (µs), wavefront occupancy (SE0–SE5), and — the central
  result — **graph replay internals are captured with full kernel identity** (count-identical to eager, ±3 boundary kernels).
- **RGP02 real-model captures.** B1 official (255 MB), F1 static_eager (263 MB), F2 pred_graph (252 MB) — 6000-dispatch
  windows inside seed-101 decode, trigger scheduled onto codec frame ≈30 via a warmup-measured decode-phase poller.
  **F4 full_graph trace unavailable on this toolchain** (dispatch windows never close on the ~7,000+-node per-frame graph;
  frame-mode hangs the CLI) — full repro chain documented for AMD.
- **RGP03 evidence.** Eager GPU idle 80.39% (probe) / 35.40% (real decode window) vs replay 41.85%; replay ≈3× denser GPU
  time on identical kernels; ~7,500 kernels/frame order-of-magnitude confirmation of the earlier estimate (0.8-frame window).
- **RGP04 disclosures.** Capture forces GPU clocks to peak. A GPU TDR at 12:42 put the box into a deterministic post-TDR
  state: model sessions generate a self-consistent but non-reference output (227 frames/no-EOS vs frozen 217/EOS) while raw
  GPU numerics probes stay healthy — all model captures are therefore labeled **STRUCTURE-ONLY**, within-session
  determinism (warmup ≡ profiled) is proven, and the same-session paired wall ratios (B1/F4 2.98×, F4/F1 2.571×) bracket the
  sealed 2.9536× without replacing it. Formal bit-exact re-captures require a driver restart/reboot (admin — pending).
- **RGP05 figures 30–36** from real data/screenshots, every figure annotated with tool, hardware, driver, capture window,
  evidence class (MEASURED_TRACE / DERIVED_FROM_MEASUREMENTS) and limitations; machine-readable `FIGURE_MANIFEST_RGP.json`.

## Not in this PR

- No changes to `research/` sealed evidence, runtime code, or earlier PRs.
- No merged-anything: draft PR, dependency branch, release assets only.

## Verification

- `profiling/rgp/SHA256SUMS` — hashes of all five raw traces (also in CAPTURE_MANIFEST.json).
- Every session record (`profiling/rgp/data/*_record.json`) contains codes/PCM hashes, frames, sr, EOS, replay and
  fallback counters, and the capture-scheduling data.
- Reproduce: `profiling/rgp/REPRODUCE.md` (no admin needed).
