# R3-02 — RGP Capture Arm Synchronization

**Mission:** QTT-GRAPH-1.2 / R3-02  ·  **Experiment:** `QTT-GRAPH-1.2-R3`
**Toolchain:** Radeon Developer Panel CLI v3.5.1.13, RGP 2.7.1.13 (Radeon Developer Tool Suite 2026-10-02-1872)
**Target:** real Qwen3-TTS-12Hz-1.7B-VoiceDesign, backend `full_graph` (F4), frozen 227-frame reference

---

## 1. Toolchain capability audit (from the installed binaries, not from documentation)

`RadeonDeveloperPanelCLI.exe --help=profiling` (verbatim capability list):

| Capability | Key / command | What it actually does |
|---|---|---|
| Capture mode | `--rgp-capture-mode {default,frame,draw,dispatch}` | selects the capture trigger class |
| Auto capture | `-a, --rgp-auto-capture frame[:N] | dispatch[:start[:count]]` | schedule a capture at a frame or at dispatch index `start` for `count` dispatches |
| Auto-capture delay | `--rgp-auto-capture-delay <ms>` | documented as "Delay in milliseconds before dispatch auto-capture starts (default: 0)"; **the anchor instant is not documented** |
| Window size | `--rgp-render-op-count <n>` | dispatches to capture in draw/dispatch mode |
| SQTT buffer | `--rgp-sqtt-buffer-size {minimum..maximum}` | size of the on-GPU trace buffer |
| Counters | `--rgp-counter-collection`, `--rgp-instruction-tracing`, `--rgp-shader-instrumentation` | optional hardware data |
| **Interactive trigger** | `c` / `capture` | **"Trigger a capture"** — documented in the same help text |
| Interactive mode set | `mode [value[:N]]` | view/set capture mode and window at run time |
| Interactive quit | `q` / `quit` | exit (flushes the trace) |
| **Export** | — | **no headless export exists**; the only CSV path is the GUI action `Save Event timing CSV` (`export_button_` / `export_menu_button_` in `EventTimingsPane`) |

RGP itself exposes only `--cleanshutdown` on its command line (strings of `RadeonGPUProfiler.exe`); it has no
export option. Nothing in this report relies on an invented flag or API.

## 2. Capture controller

`scripts/rgp_capture_controller.py` (session driver) and `scripts/r3_capture_driver.py` (one attempt)
implement three modes:

| Mode | Sequence | Purpose |
|---|---|---|
| `barrier` | start CLI → start target → wait `MODEL_READY` (target parked on a file barrier, **before any generation**) → interactive `c` → wait `RGP_CAPTURE_ARMED` → release `GO` | corrected synchronization: the capture is armed while the target is provably idle, then generation starts inside the window |
| `barrier --arm-at-s N` | release `GO`, then send `c` N seconds into the generation | mid / late steady-state ROI with no barrier inside the timed region |
| `auto` | start CLI with `--rgp-auto-capture dispatch:1:window --rgp-auto-capture-delay D`, start target after a delay, no barrier | reproduces the *original* style (delay counted from an assumed anchor) |

Observed instants are distinguished from inferred ones in every record (`capture/capture_attempts.jsonl`):

| Mark | Kind | Source |
|---|---|---|
| `CLI_PROCESS_START` | observed | `Popen()` of the CLI returned |
| `GPU_PROCESS_CONNECTED` | observed | CLI log line `Client connected` |
| `RGP_READY` | observed | CLI log `[Status] Ready for capture` / `Waiting to begin capture` |
| `RGP_CAPTURE_REQUESTED` | observed | our own write of `c` to the CLI stdin (wall clock, µs resolution) |
| `RGP_CAPTURE_ARMED` | observed | CLI log line `Successfully requested trace` (timestamped by the log reader thread) |
| `CAPTURE_COMPLETE` | observed | CLI log `Profiling (RGP) trace completed successfully` + `Trace saved to:` |
| `MODEL_READY` | observed | target writes its barrier file after the model is loaded and the runtime is installed |
| `GENERATION_START/END` | observed | target log (ISO ms) |
| ROI frame index | **inferred** | arm instant projected onto the target's own per-frame host timeline (same run); ±1 frame |

## 3. Results — every attempt, no filtering

| # | tag | variant | mode | window | verdict | trace | notes |
|---|---|---|---|---|---|---|---|
| 1 | `smoke1` | SMOKE | barrier | 200 | **CAPTURED** | 115,963,871 B | mechanism validation with a 7-frame smoke generation (`max_new_tokens=8`), not a reference run |
| 2 | `b_mid_1` | **B** | barrier, arm at +5 s | 2000 | **CAPTURED** | **193,028,849 B** | **real 227-frame reference run, codes `7de7a0ea73da...` identical to the unprofiled reference** |
| 3 | `a1_miss` | A | auto, delay 43 s | 3000 | DRIVER_ERROR (harness bug) | — | controller did not pass `--rgp-auto-capture` when only a delay was given; CLI waited forever; fixed |
| 4 | `b_init_1` | B | barrier | 3000 | CLI_START_STALLED | — | CLI stalled after `Capture API initialized successfully` |
| 5 | `b_mid_2` | B | barrier, +5 s | 2000 | CLI_START_STALLED | — | same stall, 3 attempts |
| 6 | `b_late_1` | B | barrier, +14 s | 2000 | CLI_START_STALLED | — | same stall |
| 7 | `b_early_1` | B | barrier, +1 s | 2000 | CLI_START_STALLED | — | same stall |

### 3.1 The two successful captures — measured instants

| quantity | `smoke1` | `b_mid_1` |
|---|---|---|
| CLI start → target `MODEL_READY` | 39.27 s | 39.07 s |
| `c` written → `Successfully requested trace` | **0.302 s** | **0.302 s** |
| arm → `trace completed successfully` | **2.405 s** | **2.406 s** |
| trace size | 115,963,871 B | 193,028,849 B |
| target generation wall | 10.78 s (7 frames) | **18.98 s (227 frames)** |
| target codes SHA256 | `e5b6657c...` (8-token smoke) | **`7de7a0ea73da5dc788471d24f2b2410eb66c92f99c1410078476f3f9f6a4690f`** |
| EOS | 0 | 0 |
| ROI (inferred from the same run's frame marks) | frames 0-6 | **frames ~131-133 of 227** |

The two independent processes reproduce the trigger→arm latency to **0.302 s** and the arm→complete
duration to **2.405 s / 2.406 s**. That is a deterministic mechanism, not a tuned sleep.

### 3.2 Does capture perturb the measured generation?

`b_mid_1` generated the full 227 frames in **18.983 s** while RGP was capturing, against the unprofiled
formal median of **18.6-19.1 s** (R3-04, 15 generations). The capture window closed 2.4 s after the arm,
after which the remaining frames ran at normal speed. The captured trace is therefore a *real* F4
generation with its reference identity intact — which is the property the mission's ruling requires.

## 4. Why the original timing failed — measured, not assumed

Two independent, measured mechanisms:

**(a) The auto-capture delay is not anchored at CLI start.** With the same CLI, the same target and the same
window, the file `logs/capture_matrix.jsonl` of the previous mission records `--rgp-auto-capture-delay`
45,000 ms → arm at 60,391 ms and 52,000 ms → arm at 67,105 ms, i.e. **+15.4 s / +15.1 s** relative to a
CLI-start anchor. The anchor is client-initialisation-complete. Any delay chosen to land on a dispatch
phase that starts < 15 s after CLI start can therefore only be hit by a negative delay.

**(b) Under RGP the target needs ~39 s from launch to `MODEL_READY`** (measured twice: 39.27 s, 39.07 s) —
model load itself is only 3.7 s; the rest is the RGP client initialisation/instrumentation of the HIP
process. A capture scheduled on a CLI-start anchor and aimed at "just after load" therefore lands in the
wrong place *and* the effective arming instant moves by tens of seconds.

The corrected mechanism removes both problems: the target is parked at a barrier, the arm is requested
interactively and confirmed by a parsed log line (0.302 s later), and only then is the generation released.
No sleep is used as a synchronization primitive anywhere in mode `barrier`.

## 5. Blocking failure of this session — toolchain state, with evidence

After the two successful captures, the CLI stopped completing its startup. The three distinct observed
transitions are all in `capture/raw/*_cli.log` and `logs/manual_cli_probe*.log`:

| observation | log evidence | trigger |
|---|---|---|
| `Failed to create router` and immediate exit | `logs/manual_cli_probe.log` | another RDP CLI / RGP GUI instance holds the DevDriver router |
| CLI alive but frozen after `Capture API initialized successfully`, never reaching `Profiling (RGP) feature enabled` | `logs/manual_cli_probe3/4/6.log` | observed only **after** a 193 MB HIP capture was force-loaded into the RGP GUI and the GUI was force-killed during its SQTT parse (14 GB RSS, multi-core, > 10 min without completing the load) |
| CLI works again once the stale GUI process is killed | probe6 (router free) | confirms router ownership, but the feature-enable stall persisted |

The same 193 MB trace **does** load instantly in no other tool: the GUI cannot finish loading it in this
environment, while the bundled `samples/sample_profile.rgp` loads in seconds. Recovering the CLI required a
reboot in the previous mission's environment and **a reboot is outside this mission's authority**, so the
remaining captures are recorded as **BLOCKED BY TOOLCHAIN STATE**, not as a failure of the mechanism.

## 6. What remains unverified (explicit)

| Item | Status |
|---|---|
| A. Original timing reproduction on the real model (expected `result: -2`) | **NOT COMPLETED** (CLI could not start; the harness bug of attempt 3 was fixed after the fact) |
| C. Deliberate window-miss negative control | **NOT COMPLETED** (same blocking cause) |
| D. Repeat the corrected capture in 3+ independent processes | **PARTIAL — 2 processes** (`smoke1` is a smoke workload, so only **1** independent reference-exact capture) |
| Early / late steady-state ROI | **NOT COMPLETED** (only the mid ROI exists) |

These are recorded as open items in R3-10 and in the final acceptance matrix.

## 7. Verdict

| Question | Verdict |
|---|---|
| Is the capture-window/arm mismatch understood? | **YES — measured** (two mechanisms, §4) |
| Is the corrected synchronization implemented and demonstrated on the real model? | **YES** — 2 captures, one of them a reference-exact 227-frame F4 generation |
| Is the real F4 ROI reproducible at will? | **PARTIAL** — 1/1 reference-exact attempt succeeded; the repeat attempts were blocked by toolchain state |
| Does capture perturb the science? | **NO for identity** (codes identical); **YES for timing** (clocks are locked to peak during capture, so captured runs are never used for performance numbers) |
| Negative controls completed? | **NO — BLOCKED** |
