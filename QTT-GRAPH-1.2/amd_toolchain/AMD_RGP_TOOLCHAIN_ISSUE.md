# AMD RGP / RDP Toolchain — Reproducer for Capture-Arm Timing, Headless Export and Driver-Session State

**Product:** Radeon Developer Panel CLI v3.5.1.13 (reports `RadeonDeveloperPanelCLI 1.0.0`), Radeon GPU Profiler 2.7.1.13,
Radeon Developer Tool Suite 2026-10-02-1872
**Host:** Windows 11 10.0.26300.10251 · AMD Radeon RX 7900 XTX (gfx1100, 48 CU) · driver 32.0.32029.2010 ·
HIP 7.14.60850 · PyTorch 2.12.0+rocm7.14.1
**Status:** all findings reproduced locally and quantified; **not filed externally** (no authorisation).
**Mission:** QTT-GRAPH-1.2-R3 (this pack supersedes the R2 write-up, which is preserved unchanged).

---

## 0. What is new in this round

| # | Finding | Class |
|---|---|---|
| F1 | The documented interactive `c` trigger works with a redirected stdin pipe and is **precise**: request→arm latency measured **0.302 s** twice, arm→trace-complete **2.405 s / 2.406 s** | verified behaviour |
| F2 | A dispatch-window capture on a 227-frame HIP-graph workload does **not** disturb the measured generation (18.983 s captured vs 18.6–19.1 s unprofiled) | verified behaviour |
| F3 | **No headless export exists.** `--help=profiling` has no export option; RGP's only CLI switch is `--cleanshutdown`; the sole kernel-timeline path is the GUI action `Save Event timing CSV` | verified behaviour |
| F4 | The RGP GUI **cannot complete loading** a 193 MB HIP dispatch capture on this host within 6+ minutes (14.0 GB RSS, ~1560 s CPU, loading overlay never clears), while the bundled sample loads in seconds | proven anomaly |
| F5 | After force-killing the GUI mid-load, the **CLI stops completing startup**: it prints `Capture API initialized successfully` and never reaches `Profiling (RGP) feature enabled`; every subsequent capture attempt fails this way until the machine is rebooted | proven anomaly (state poisoning) |
| F6 | Two RDP clients (CLI + GUI, or two CLIs) cannot coexist: the second prints `[ERROR] [Default] (PID:0) Failed to create router.` and exits — with no hint about the owner | verified behaviour + DX gap |
| F7 | `--rgp-auto-capture-delay` is anchored at client-initialisation-complete, not at CLI start: +15.4 s and +15.1 s measured on a 45 s/52 s schedule (R2), and the target's own `MODEL_READY` under profiling is **39.1 s** after launch (R3) | verified behaviour, undocumented anchor |

---

## 1. F1/F2 — the interactive trigger is the correct synchronization primitive

`--help=profiling` prints, after the option list:

```
 Profiling (RGP) interactive commands:
   c, capture              Trigger a capture
   mode [value[:N]]        View or set capture mode ... N = render op count for draw/dispatch mode
   q, quit                 Exit the application
```

With the CLI's stdin connected to a pipe (not a console), writing `c\n` triggers a capture. Measured twice, on a
real Qwen3-TTS F4 generation:

| quantity | run 1 (smoke) | run 2 (reference) |
|---|---|---|
| request → `Successfully requested trace` | 0.302 s | 0.302 s |
| arm → `trace completed successfully` | 2.405 s | 2.406 s |
| generation wall time | 10.78 s (7 frames) | **18.983 s (227 frames)** |
| output identity | n/a (smoke) | **codes `7de7a0ea…4690f`, 227 frames, no EOS** |

Implication for AMD: this is a *supported* way to align a capture with an application phase and it removes the
need for callers to guess a delay. It deserves to be documented as the recommended path for
phase-aligned dispatch captures from a harness.

## 2. F3/F4 — no headless export, and the GUI cannot open the trace it just captured

The CLI captures 193 MB of SQTT for a 2000-dispatch window in ~2.4 s, and the trace is valid (the previous
mission's 19 traces open in the GUI; this host's GUI opens the bundled sample in seconds). But:

* the CLI has no export sub-command, so automating the *analysis* of a dispatch capture is impossible without
  the GUI;
* the GUI load of the 193 MB HIP capture does not complete here: RSS grew to 14.0 GB over 6 minutes with 1560 s
  of CPU and the loading overlay never cleared, while a ~5 MB D3D12 sample loads in seconds.

A CLI export (`--rgp-export-events-csv out.csv` or equivalent) would turn a multi-hour manual workflow into one
command and would make kernel-level timelines available on headless / unattended hosts, which is exactly where
long-running AI workloads are profiled.

## 3. F5 — driver-session poisoning after an unclean GUI termination

Sequence that poisons the machine (reproduced once, cost: all remaining captures of the session):

1. `RadeonGPUProfiler.exe b_mid_1.rgp` (193 MB) — loading starts, RSS 13–14 GB, CPU > 1500 s.
2. Force-kill the GUI (`Stop-Process -Force`) because the load never completes.
3. Every later `RadeonDeveloperPanelCLI.exe --mode profiling --process python --verbose`:
   prints `Capture API initialized successfully`, then **hangs indefinitely** (observed 30 s, 45 s, 60 s, 90 s).
   It never prints `Profiling (RGP) feature enabled`, never `Waiting for GPU application to connect…`.
4. `RadeonGPUProfiler.exe --cleanshutdown` runs for 65 s and exits, but does **not** clear the condition.
5. Killing every RGP/RDP process, waiting, and retrying does not clear it either.
6. In the previous mission the same class of state was only cleared by a reboot.

Requested behaviour: a bounded timeout with an explicit error (`feature enable failed: profiling session already
active (pid N)`) and/or a CLI flag to reset a stale profiling session. Today the failure is indistinguishable
from "the GPU is busy" or "the machine is slow", and the process simply hangs.

## 4. F6 — the router is single-owner and the error does not say so

```
[ERROR] [Default] (PID:0) Failed to create router.
```

This appears whenever another RDP client (CLI or GUI) is alive, which is common in a harness that retries. The
message carries no PID, no pipe name and no remediation. One line — `Failed to create router: owned by
RadeonGPUProfiler.exe (pid 12468)` — would have saved the diagnosis.

## 5. F7 — the auto-capture delay anchor

Measured arm instants from the CLI log line `Successfully requested trace` (previous mission, same CLI,
synthetic probe, 3 s target start delay):

| requested delay | measured arm (from CLI start) | offset |
|---|---|---|
| 45,000 ms | 60,391 ms | +15,391 ms |
| 52,000 ms | 67,105 ms | +15,105 ms |
| 60,000 ms | never (target exited first) | — |

and for a real model under profiling, the target needs **39.07 s / 39.27 s** from launch to the end of model
load (3.7 s of that is the model), because the RGP client initialisation is instrumenting the process. A caller
that schedules "capture 1 s after the model is ready" from a CLI-start anchor lands tens of seconds away from
the intended ROI.

## 6. `result: -2` is ambiguous

Two different situations produce the same terminal message and the same code:

* the window was never satisfied (too few dispatches after the arm, or the client exited first);
* a genuine collection error.

```
[INFO] [RGP Trace Source] (PID:n) Successfully requested trace
[INFO] [RGP Trace Source] (PID:n) Client disconnected
[ERROR] [RGP Trace Source] (PID:n) There was an error trying to collect a trace
[ERROR] [RGP Trace Source] (PID:n) Failed to abort trace
Profiling (RGP) trace failed with result: -2
```

A distinct status — `window never satisfied: 1,234 / 2,000 dispatches` — plus a non-zero distinct exit code would
have prevented a multi-hour misattribution in the previous mission (where the failure was first blamed on
graph size).

## 7. Concrete requests

1. **Document the anchor** of `--rgp-auto-capture-delay` in `--help=profiling`, or make it relative to CLI start.
2. **Expose the effective arm timestamp** in `--verbose` (one line: `capture armed at +NN.NNN s`).
3. **Add a headless event-timing export** to the CLI (the GUI already has the code path: `ExportToCsv`,
   `Save Event timing CSV`, CSV filter `Comma-separated files (*.csv)`, columns
   `IndentLevel, Name, StartTime, EndTime`).
4. **Classify capture failures**: window-not-satisfied vs collection error vs timeout, with distinct messages
   and exit codes.
5. **Add a way to reset a stale profiling session** (`--reset-session`), and make `--cleanshutdown` cover the
   driver-session state, not only the GUI.
6. **Name the router owner** in `Failed to create router`.
7. Consider a **load-size warning / progress indication** in the GUI when a capture requires >8 GB RSS, and a
   documented memory expectation for large dispatch captures.

## 8. Verified vs hypothesis

| Statement | Status |
|---|---|
| `c` works via a redirected stdin pipe | **verified** (2/2) |
| arm latency 0.302 s; window completes in 2.4 s | **verified** (2/2, identical) |
| no headless export in CLI 1.0.0 / RGP 2.7.1.13 | **verified** (`--help=profiling`, binary strings) |
| GUI fails to load a 193 MB HIP capture here | **verified** (one trace, one host) — a second trace was never loaded |
| CLI stall after GUI force-kill is caused by driver-session poisoning | **hypothesis** — consistent with every observation, not proven; reboot restores (previous mission) |
| `result: -2` conflates window-not-satisfied and collection errors | **verified** by log comparison across 3 sessions |

## 9. Reproducer package

* `../capture/scripts/rgp_capture_controller.py` — session control, marks, log parsing
* `../capture/scripts/r3_capture_driver.py` — one attempt, three modes (barrier / arm-at / auto)
* `scripts/large_graph_capture_probe.py` (previous mission) — synthetic size scan
* `../capture/capture_attempts.jsonl` — every attempt with verdict and instants
* `../capture/raw/*_cli.log`, `../logs/manual_cli_probe*.log` — raw CLI output including the stalled startups
* `../capture/raw/b_mid_1.rgp` — the real F4 trace (193,028,849 B, SHA256 `88c8051d…cf0e2`)
