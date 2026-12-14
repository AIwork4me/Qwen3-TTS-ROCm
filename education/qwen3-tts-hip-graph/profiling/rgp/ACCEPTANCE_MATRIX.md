# Acceptance Matrix — QTT-GRAPH-1.1-RGP

Mission gates (RGP00–RGP07) with their outcomes. Evidence pointers are relative to this
directory; "STRUCTURE-ONLY" = real RGP GPU evidence, workload content drifted after the
12:42 TDR (see ENVIRONMENT.md §Deviations) — not formal bit-exact evidence.

## RGP00 Toolchain qualification — PASS

| Gate | Outcome |
|---|---|
| All five executables present | PASS (`RGP_CAPABILITY_REPORT.md` table) |
| Version + provenance + hash recorded | PASS (GPUOpen official zip, SHA256 `128fdebb…`) |
| Existing driver reused | PASS (32.0.32029.2010 unchanged; no ROCm/PyTorch change) |
| `--version`, `--system-info`, `--help=profiling` | PASS (logs in `logs/` via session logs) |
| RDS behaviour | Documented: CLI must run WITHOUT RDS/GUI (router conflict) |
| RX 7900 XTX recognized, Developer Mode path working | PASS (`Client connected [… HIP]`) |
| Dispatch Capture supported | PASS (dispatch-mode captures succeeded) |
| GPU event timing capability | PASS (100 MHz timestamp; µs timelines rendered) |

## RGP01 Minimal probe — PASS

| Gate | Outcome |
|---|---|
| minimal_eager.rgp + minimal_hip_graph.rgp | PASS (`raw/minimal_eager_c02.rgp`, `raw/minimal_hip_graph_c02.rgp`) |
| File parses / API=HIP / GPU=7900 XTX | PASS (RGP title bar + System information) |
| Real GPU compute dispatch | PASS (per-kernel Event statistics) |
| GPU Event Timing | PASS (per-event Start/End/Duration, µs) |
| Wavefront activity | PASS (SE0–SE5 occupancy pane) |
| Graph replay internals observable | PASS (identical per-kernel counts inside replay window) |
| Truncation / missing events | none observed at 3000 ops/high SQTT |

## RGP02 Qwen3-TTS backends — PARTIAL (F4 unavailable, cause documented)

| Backend | Sessions | .rgp | Verdict |
|---|---|---|---|
| F1 static_eager | c01 (+ 1 crashed warmup) | 263,388,137 B | CAPTURED (STRUCTURE-ONLY) |
| B1 official | c01 | 255,313,616 B | CAPTURED (STRUCTURE-ONLY) |
| F2 pred_graph | c01 | 252,680,264 B | CAPTURED (STRUCTURE-ONLY; predictor graph replays visible as 227 replays, 0 fallbacks) |
| F4 full_graph | c02, c03 (+ c01/c07 crashed warmups) | none | UNAVAILABLE — dispatch windows never close on the giant per-frame graph; frame mode hangs the CLI (full repro chain in RGP_CAPABILITY_REPORT.md) |
| Probe (eager+graph) | c01, c02 | 19.6 MB / 40.7 MB, 28.0 MB / 49.0 MB | CAPTURED (VALID) |

Per-backend independent-profile count: the mission asked for ≥3 valid profiles per
backend; the TDR window and the giant-graph limitation reduced this to 1 captured
trace each for B1/F1/F2 and 0 for F4, with all failures, their causes and the harness
records of every attempt retained (`data/*_record.json`, `logs/`). Retrying after the
pending environment repair (driver restart/reboot, admin) is the documented path to
the full 3× matrix.

## RGP03 Hardware evidence — DELIVERED (within documented limits)

| Evidence | Status |
|---|---|
| Dispatch counts per kernel type | PASS (UIA-extracted Overview tables) |
| GPU event start/end/duration | PARTIAL (per-event in GUI; automation-reachable samples only) |
| Pipeline/kernel identity + shader names | PASS (`at::native::…` names; `data/*event_rows*`) |
| Queue / command buffer info | PASS ("Launched from Queue index 1"; System activity view) |
| GPU active vs idle | PASS (verbatim idle %: 80.39 / 41.85 / 35.40) |
| Wavefront occupancy | VISUAL PASS (screenshots); numeric export UNAVAILABLE in RGP 2.7 |
| Clock behaviour | PASS (documented: capture forces peak clocks) |
| Event-count taxonomy respected | PASS (RGP events ≠ GPU kernels ≠ API launches kept separate) |
| ~7,700 kernels/frame | PARTIALLY CONFIRMED (~7,500/frame order from 0.8-frame window) |

## RGP04 Scientific correctness — DISCLOSED / PARTIAL

| Gate | Outcome |
|---|---|
| Codec tokens / PCM / frames / sr / EOS / replays / fallbacks recorded | PASS (every session's `*_record.json`) |
| Bit-exact vs untouched reference | **NO for model sessions** — post-TDR drift (227 frames/no-EOS vs 217/EOS); disclosed everywhere; within-session warmup≡profiled bit-identical |
| Profiling impact on clocks | DISCLOSED (peak-clock forcing at arm) |
| Profiling impact on wall time | DISCLOSED (profiling wall values never replace sealed 2.9536×) |
| Clean reference check tooling | PASS (`scripts/clean_reference_check.py`, `data/clean_reference_check_result.json`) |

## RGP05 Figures — DELIVERED (7 figures)

fig30/32 (B1+F1 event timing), fig31 (replay internals, probe), fig33 (dispatch counts),
fig34 (wavefront occupancy), fig35 (active/idle), fig36 (CPU/GPU synthesis).
All carry tool/hardware/driver/window/evidence-class/limitations annotations;
`FIGURE_MANIFEST_RGP.json` is the machine-readable index.

## RGP06 Alternative path — NOT NEEDED for capability; failure layers documented

RGP itself worked (no ETW/GPUView fallback required). The F4 giant-graph capture
failure is documented at repro-chain level inside RGP_CAPABILITY_REPORT.md for the
AMD profiling tools team.

## RGP07 GitHub delivery

Branch `research/qtt-graph-1.1-rgp-profiling` off PR #7 head `010c472`
(dependency branch, REST-published), raw .rgp files as release assets on
`qtt-rgp-profiles-evidence` (draft) with `SHA256SUMS`, Draft PR only, PR #6/#7
content untouched.
