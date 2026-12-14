# RDP/RGP Dispatch Capture Silently Arms After the Target's Dispatch Phase

**Issue type:** capture-scheduling behaviour + error reporting (not a GPU or driver fault)
**Product:** Radeon Developer Panel CLI / Radeon GPU Profiler 2.7.1.13
**Status:** reproduced and quantified locally; **not** filed externally (no authorisation)

---

## Summary

`--rgp-auto-capture-delay <ms>` does not appear to be anchored at CLI process start. In our
measurements the trace request fires at **client-initialisation-complete + delay**, which
was **15.1 s and 15.4 s later** than `CLI_start + delay` for the same target (two runs,
0.3 s apart). If a caller tunes the delay so the capture lands on a short
dispatch-producing phase of the target, the arm can fall at or after the end of that
phase. The capture then sits at `[Status] Capturing` / `0%` and finally fails with:

```
[INFO]  [RGP Trace Source] (PID:nnnn) Successfully requested trace
[Status] Capturing
[INFO]  [RGP Trace Source] (PID:nnnn) Client disconnected
[ERROR] [RGP Trace Source] (PID:nnnn) There was an error trying to collect a trace
[ERROR] [RGP Trace Source] (PID:nnnn) Failed to abort trace
Profiling (RGP) trace failed with result: -2
```

No trace file is written, and **nothing distinguishes "the window never received enough
dispatches" from "the GPU/driver failed"** in the CLI output or the exit code.

This cost us a misdiagnosis: we initially attributed the failure to graph size. A
model-independent reproducer showed that is wrong (see §5).

## 1. Environment

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX (gfx1100, Navi 31, Device ID 744C rev C8) |
| GPU driver | 32.0.32029.2010 (Adrenalin packaging 26.20.29.02-261116a-206168C, 26.11.2, 2026-11-16) |
| OS | Windows 11 Pro build 26100 |
| HIP runtime | 7.14.60850 (`C:\Windows\System32\amdhip64_7.dll`) |
| PyTorch | 2.12.0+rocm7.14.1 (Python 3.12.16) |
| RDP CLI | `RadeonDeveloperPanelCLI 1.0.0` |
| RGP | 2.7.1.13 |
| Suite | Radeon Developer Tool Suite 2026-10-02-1872 (zip SHA256 `128fdebb889d1fda1d04ba9e4792fbef1b18c086b4e901642262653a7a53917e`) |
| Session | RDP CLI run standalone; RadeonDeveloperService.exe and any RGP GUI closed (they hold the DevDriver router and cause `Failed to create router`) |

## 2. Minimal reproduction

Source: `large_graph_capture_probe.py` (in this directory's `scripts/`). It uses only
PyTorch elementwise ops, builds a HIP graph of a requested number of kernel nodes, prints
phase markers, replays in a loop, and optionally synchronises per replay.

Full launch (the failing configuration we reproduced):

```powershell
# 1) start the CLI first
RadeonDeveloperPanelCLI.exe --mode profiling --process python ^
  --rgp-capture-mode dispatch ^
  --rgp-auto-capture dispatch:1:100000 ^
  --rgp-render-op-count 100000 ^
  --rgp-auto-capture-delay 60000 ^
  --rgp-sqtt-buffer-size high --verbose -o out.rgp

# 2) 3 s later, start the target:
#    --nodes 128 --silent 45 --duration 8 (8 s of continuous graph replay)
python large_graph_capture_probe.py --nodes 128 --silent 45 --duration 8
```

- **Graph node count:** 128 kernel nodes, **1** memcpy-free chain, 127 edges —
  **queried** with `hipGraphGetNodes` / `hipGraphGetEdges` on the real `hipGraph_t`
  (obtained via `torch.cuda.CUDAGraph(keep_graph=True).raw_cuda_graph()`), not estimated.
- **Render op count (window):** 100,000 — deliberately larger than a single replay (128
  dispatches), yet smaller than the ≈3.1 M dispatches the 8 s phase actually produces.
- **SQTT configuration:** `--rgp-sqtt-buffer-size high`; **no** `--rgp-instruction-tracing`,
  **no** `--rgp-counter-collection`, **no** `--rgp-shader-instrumentation`.

## 3. Expected vs actual

| | |
|---|---|
| **Expected** | The capture arms ~60 s after CLI start, collects 100,000 dispatches from the ongoing replay loop (≈1 s of work), writes `out.rgp`, exits 0. |
| **Actual (delay 60,000 ms)** | The trace request never fires before the target exits. CLI prints `Capturing` at 0 %, then `There was an error trying to collect a trace` / `Failed to abort trace` / `result: -2`. **No file, no distinct error class, exit indistinguishable from a GPU fault.** |
| **Control (delay 45,000 / 52,000 ms, same target, same window)** | Captured successfully: 270,162,595 B and 269,896,963 B traces. |

Measured arm instants (parsed from the CLI log line `Successfully requested trace`):

| requested delay | measured arm (from CLI start) | offset |
|---|---|---|
| 45,000 ms | 60,391 ms | **+15,391 ms** |
| 52,000 ms | 67,105 ms | **+15,105 ms** |
| 60,000 ms | never | target exited first |

## 4. First failure "scale" — it is not scale

The first failure in this series was **not** at a large graph: it was a **128-node** graph
(0.09 % of the 32,768-node graphs that capture fine) with an 8 s dispatch phase and a
60,000 ms delay. Symmetrically, a 9.15 s real-model generation failed at both 500 and
3000 render ops. Window size and graph size were never the discriminating variables.

## 5. Evidence that graph size is not involved

19/22 sessions captured across:

- **node counts** 7, 128, 512, 1024, 2048, 4096, 8192, 16384, **32768** (queried);
- **window/node ratios** 0.09, 0.125, 0.18, 0.37, 0.73, 1.0, 1.5, 2.0, 5.9, 23, 428;
- **SQTT** `default`, `high`, `maximum`;
- **synchronisation** continuous replay vs `hipStreamSynchronize` after every replay;
- graphs of ≈50 ms replay duration, matching the real workload that originally failed.

The 32,768-node graph replays in ≈50 ms with a 3,000-dispatch window (9 % of one replay)
and captures normally.

## 6. What we are asking AMD to consider

1. **Document the anchoring of `--rgp-auto-capture-delay`.** If it is intended to run from
   process start, this is a behaviour bug; if it runs from client-initialised, say so in
   `--help=profiling`, because callers schedule captures against target phases.
2. **Distinguish "window not satisfied" from "capture failed".** A window that never
   reaches its render-op count currently reports `result: -2` after the client exits —
   the same code as a genuine collection error. A distinct status (e.g. "window never
   satisfied: N/M dispatches") would have prevented a multi-hour misattribution.
3. **Consider a timeout/deadline for an unsatisfied window** with an explicit message,
   instead of waiting for the client to disconnect.
4. Optionally expose the effective arm timestamp in `--verbose` output so callers can
   verify alignment without parsing progress text.

## 7. Not a TDR, not an application fault

- In no session did the target application raise an exception or crash; the probe wrote a
  complete result (e.g. 24,645 completed replays) in every failing run.
- No Windows display-driver timeout (event 4101/4102) occurred during these captures.
- No GPU reset, no driver reinstall, no TDR setting was changed (`TdrDelay`,
  `TdrDdiDelay`, `TdrLevel` all unset/default).

## 8. CLI-only?

Untested. GUI capture was not exercised in this mission (the GUI was only used to view
traces), so we make **no claim** about whether the same anchoring behaviour affects
interactive GUI captures. If the GUI's interactive `c` trigger arms at the moment of the
keypress, it would be immune — which would also make it a useful cross-check.

## 9. Attachments in this pack

- `scripts/large_graph_capture_probe.py` — minimal reproducer (queried node counts).
- `scripts/r2_capture.ps1` — driver that measures the effective arm instant.
- `logs/capture_matrix.jsonl` — all 22 sessions with verdicts, sizes, replays, arm offsets.
- `logs/e8_s8_d60000_cli.log` — the minimal failing log.
- `logs/e8_s8_d45000_cli.log` — the matching successful control.
- `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md` — full analysis.
