# QTT-GRAPH-1.1-RGP + R2 (draft): native Windows GPU kernel timeline, and why the F4 capture really failed

**Dependency branch: based on PR #7 head `010c472` (`research/qtt-graph-1.1-publication-evidence`, unmerged).**
This PR adds only `education/qwen3-tts-hip-graph/profiling/rgp/` plus the R2 pack under it. Raw `.rgp` traces
(9–270 MB) are **not** in git — they are assets of the **draft** release `qtt-rgp-profiles-evidence`
(draft ⇒ not publicly downloadable until published). PR #6 sealed results (2.9536×, 60/60) and PR #7 content are untouched.

## Round 1 — what was delivered

- **RGP00 — PASS.** Official GPUOpen suite 2026-10-02-1872 (RGP 2.7.1.13), zip SHA256-verified; sealed driver
  32.0.32029.2010 / torch 2.12.0+rocm7.14.1 unchanged; no admin. The CLI must run standalone
  (RDS or a running RGP GUI holds the DevDriver router).
- **RGP01 — PASS.** Real GPU dispatch timelines for eager **and** HIP-graph workloads: HIP API identified,
  per-kernel event statistics, µs event timing, wavefront occupancy, and graph replay internals visible with
  full kernel identity.
- **RGP02 — PARTIAL.** B1 (255 MB), F1 (263 MB), F2 (253 MB) captured, all **STRUCTURE-ONLY** (drifted content).
  F4: **no trace**.
- **RGP03/05 — delivered** within documented limits; figures 30–36 annotated with class + limitations.

## Round 2 (R2) — what changed, and the three headline results

### 1. The reference did not come back after a clean restart — REFERENCE_NOT_RECOVERED

Four backends × two independent fresh processes, plus diagnostics: **11 runs, one codes hash, 227 frames,
no EOS** (reference is 217 frames with EOS). Bounded diagnostics rule out MIOpen user DB, MIOpen cache,
hipRTC include shims, and code/model/sampling/driver/packages/Windows-update deltas. The drift **survives a
normal restart**. The previous "post-TDR MIOpen solver selection" hypothesis is **withdrawn — unsupported**.
See `REFERENCE_RECOVERY_REPORT.md`.

### 2. Graph size was never the problem — the capture armed too late

A model-independent reproducer captured dispatch windows on HIP graphs of **7 … 32,768 kernel nodes**,
with **API-queried** node counts (`hipGraphGetNodes` on a real `hipGraph_t`), window/node ratios
**0.09 … 2.0**, SQTT `default`/`high`/`maximum`, with and without per-replay sync:

> **19 / 22 sessions captured.** No failure at any node count. The 3 failures are deliberate controls.

The real trigger is **when the capture arms**. `--rgp-auto-capture-delay` does not anchor at CLI process
start: measured effective arm was **+15,391 ms** and **+15,105 ms** later than `CLI_start + delay` for the
same target. The original F4 harness assumed `CLI_start + delay` and aimed frame 30 of a **9.15 s**
profiled generation at that instant — so the arm fell at/after the end of the generation, the window never
received dispatches, and the CLI reported `result: -2` at `0%`. Long generations (F1 23.5 s, B1 27.3 s,
F2 ≈21 s) absorbed the same offset and captured; only F4 (9.15 s) did not. That also explains why
**500** and **3000** render ops failed identically: window size was never the variable.
See `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md`.

### 3. Seven published claims corrected

Probe count-identity no longer implies F1/F4 sequence equality; 31.527→10.782 ms and 80.39→41.85 % are
labelled **probe capture-window** numbers; ≈7,500 kernels/frame is a **partial-window order-of-magnitude**
estimate; B1/F4 2.98× and F1/F4 2.571× are marked **informal, drifted, F4-trace-less**; the 2.9536× is not
attributed wholly to host launch overhead; the real F4 kernel count is **not** claimed constant. The probe
graph is **≈700 nodes/replay**, not ≈7.

## Not in this PR

- No changes to `research/` sealed evidence, runtime code, or earlier PRs; no re-run of the formal matrix.
- **No real F4 trace.** R2-04/R2-05 are **BLOCKED** by the reference gate — the mission forbids large-scale
  model capture while the environment is unrecovered. F4 remains **class D**.

## Verification

- `profiling/rgp/SHA256SUMS` — all raw traces + every R2 artifact.
- `profiling/rgp/CAPTURE_MANIFEST.json` — evidence classes, drift record, R2 matrix summary.
- `profiling/rgp/r2/logs/capture_matrix.jsonl` — 22 sessions with verdicts, sizes, replays, arm offsets.
- `profiling/rgp/r2/scripts/large_graph_capture_probe.py` — the reproducer (queried node counts).
- `profiling/rgp/REPRODUCE.md` — how to re-run everything without admin.
