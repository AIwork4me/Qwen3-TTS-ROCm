# Acceptance Matrix — QTT-GRAPH-1.1-RGP + R2

Evidence classes: **A** minimal probe (direct), **B** model STRUCTURE-ONLY,
**C** sealed formal performance, **D** hardware evidence not obtained.
"STRUCTURE-ONLY" = real RGP GPU evidence whose workload content drifted after the
2026-12-14 driver timeout (see `ENVIRONMENT.md`, `REFERENCE_RECOVERY_REPORT.md`).

## Round 1 gates (RGP00–RGP07)

| Gate | Outcome |
|---|---|
| RGP00 toolchain qualification | **PASS** — 5 executables, versions + zip SHA256, sealed driver reused, no admin |
| RGP01 minimal probe | **PASS** — eager + HIP-graph dispatch timelines, per-kernel statistics, µs event timing, wavefront occupancy, replay internals visible |
| RGP02 Qwen3-TTS backends | **PARTIAL** — B1/F1/F2 captured (class B); **F4 no trace** (class D) |
| RGP03 hardware evidence | **DELIVERED within limits** — counts, identities, queue info, active/idle, occupancy (visual) |
| RGP04 scientific correctness | **PARTIAL** — every session records codes/PCM/frames/EOS/replays/fallbacks; **no model session matches the frozen reference** |
| RGP05 figures | **DELIVERED** — figs 30–36, all annotated with tool/hardware/window/class/limits |
| RGP06 alternative path | **NOT NEEDED** — RGP itself worked; no ETW/GPUView fallback required |
| RGP07 GitHub delivery | **PASS** — draft PR #9, raw traces as draft-release assets |

## R2 gates

| Gate | Outcome | Evidence |
|---|---|---|
| R2-00 safe environment recovery | **PASS** | assets + git bundle + SHA256 inventory in `_R2_BACKUP/20261214_141957`; normal restart at 14:13:34; no competing GPU job; TDR settings unset; no profiler attached to reference runs |
| R2-01 frozen bit-exact reference | **FAIL (REFERENCE_NOT_RECOVERED)** | 8 runs / 4 backends × 2 independent processes + 3 diagnostics: **1 distinct codes hash, 227 frames, 0 EOS** (`REFERENCE_RECOVERY_REPORT.md`) |
| R2-02 audit + correct RGP claims | **PASS** | 7 mandated corrections applied to this report, `CAPTURE_MANIFEST.json`, `PR_BODY.md`, `RGP_CAPABILITY_REPORT.md`, `GPU_PROFILING_REPORT.md`, figure captions; probe-node-count error corrected |
| R2-03 large HIP graph reproducer | **PASS** | `large_graph_capture_probe.py` + `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md`; 22 sessions, **graph size falsified**, **arm-timing trigger reproduced and quantified** |
| R2-04 real Qwen3-TTS F4 timeline | **BLOCKED** | mission gates R2-04 on R2-01 recovery, which failed; F4 trace remains class D |
| R2-05 formal F1/F4 hardware comparison | **BLOCKED** | requires R2-04 |
| R2-06 AMD toolchain reproducer | **PASS (delivered, not filed)** | `AMD_RGP_TOOLCHAIN_ISSUE.md`; not submitted externally (no authorisation) |
| R2-07 publication assets + GitHub closure | **PASS** | R2 pack + SHA256SUMS + PR #9 update |

## What R2 changed in the scientific record

| Previous statement | R2 status |
|---|---|
| "Dispatch capture cannot close a window over the giant per-frame graph" | **WITHDRAWN** — falsified: 32,768-node graphs (≈50 ms replays) capture normally |
| "Graph size explains the F4 failure" | **REPLACED** — the capture armed at/after the end of a 9.15 s dispatch phase; measured arm = client-init + delay |
| "Post-TDR MIOpen solver selection is the working hypothesis for the drift" | **WITHDRAWN** — restoring the MIOpen DB, disabling the cache, and removing hipRTC shims all change nothing; immediate find cannot run |
| "Reboot will restore the reference" | **FALSIFIED** — the drift survives a normal restart |
| "Probe graph ≈7 nodes/replay" | **CORRECTED** — ≈700 kernel nodes per replay |
| "Probe count-identity ⇒ F1/F4 sequence equality" | **CORRECTED** — probe-only property; F4 unproven |
| Sealed **2.9536×** | **UNCHANGED** (class C, not re-run) |

## Outstanding work (explicitly not done)

1. Full cold power cycle, then re-run `r2_reference_check.py` — the only untried step that
   re-initialises GPU device state a warm restart preserves.
2. Re-capture F4 with a corrected arm alignment (now measured) — requires (1) first.
3. GUI-vs-CLI capture comparison (dimension F of R2-03) — not tested.
4. Numeric bit-level diff against a sealed reference tensor, if (1) fails.
