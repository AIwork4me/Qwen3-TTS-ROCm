# Large HIP Graph Capture — Root Cause Report

QTT-GRAPH-1.1-RGP-R2 / R2-03 · RX 7900 XTX (gfx1100) · driver 32.0.32029.2010 ·
Radeon Developer Tool Suite 2026-10-02-1872 (RGP 2.7.1.13) · torch 2.12.0+rocm7.14.1

## Verdict

**Graph size is not the trigger.** The prior working explanation — "dispatch-mode RGP
capture cannot close a window over a giant per-frame HIP graph" — is **falsified**.
A model-independent reproducer captured dispatch windows on HIP graphs from **7 to 32,768
kernel nodes**, including a 32,768-node graph whose replay time (≈50 ms) brackets F4's
per-frame time (≈40 ms), with window/node ratios from **0.09 to 2.0**, at SQTT
`default`/`high`/`maximum`, with and without per-replay host synchronisation, and with
and without interleaved H2D copy nodes: **19 of 22 sessions captured; every failure is
explained by when the capture armed, never by graph size.**

The real trigger is **capture-arm timing**: `--rgp-auto-capture-delay` does **not**
anchor at CLI process start. The effective arm happens at

> **arm ≈ client-initialisation-complete + requested_delay**

measured here as **requested_delay + 15.1 s** and **+15.4 s** in two independent runs of
the same target. The original F4 harness assumed `arm = CLI_start + delay` and scheduled
frame 30 of a **9.15 s** profiled generation onto that assumed instant. With a client-init
latency of the same order, the arm landed at/after the end of the generation, so the
window never received dispatches and the CLI reported `result: -2`. Backends with long
profiled generations (F1 23.5 s, B1 27.3 s, F2 ≈21 s) absorbed the same offset and
captured successfully; only F4 (9.15 s) did not.

## 1. Node counting — queried from the HIP runtime, not inferred

`large_graph_capture_probe.py` builds a graph through `torch.cuda.CUDAGraph(keep_graph=True)`,
obtains the genuine `hipGraph_t` via `raw_cuda_graph()`, and calls **`hipGraphGetNodes`**
plus **`hipGraphGetEdges`** from `C:\Windows\System32\amdhip64_7.dll` with explicit 64-bit
ctypes signatures. No Python object address is ever passed as a graph handle; if the
handle is unavailable the count is labelled `DERIVED` instead of `QUERIED`.

| target | queried nodes | queried edges | provenance |
|---|---|---|---|
| 7 | 7 | 6 | QUERIED |
| 128 | 128 | 127 | QUERIED |
| 512 | 512 | 511 | QUERIED |
| 1024 | 1024 | 1023 | QUERIED |
| 2048 | 2048 | 2047 | QUERIED |
| 4096 | 4096 | 4095 | QUERIED |
| 8192 | 8192 | 8191 | QUERIED |
| 16384 | 16384 | 16383 | QUERIED |
| 32768 | 32768 | 32767 | QUERIED |

`hipGraphGetNodes` returned `hipSuccess` in every case. **`hipGraphNodeGetType` could not
be used**: on this HIP build it returns `hipErrorInvalidValue (1)` for nodes obtained from
a PyTorch-captured graph, for every node and every calling form tried. Node **types are
therefore not claimed**; the node-type histogram is reported as UNAVAILABLE rather than
guessed, and kernel identity inside the window is evidenced separately by RGP event
statistics. Node **count and edge count are API-verified**.

## 2. Experiment matrix

Protocol per session (identical to the qualified probe protocol): CLI starts first, the
probe target starts 3 s later, a silent window (no GPU work) precedes a steady replay
phase, then a settle window with no GPU work; the target exits after the settle window.
Watchdog: hard deadline, 2 GB trace cap, CLI survivor cleanup. Every session records
whether the *GPU workload* completed independently of whether the *capture* completed.

| session | nodes | window | win/nodes | SQTT | sync/replay | verdict | trace bytes | replays in steady |
|---|---|---|---|---|---|---|---|---|
| v_007_w3000 | 7 | 3000 | 428.6 | high | no | CAPTURED | 19,307,929 | 521,653 |
| e1_00128_w3000 | 128 | 3000 | 23.4 | high | no | CAPTURED | 14,525,393 | 84,075 |
| e1_00512_w3000 | 512 | 3000 | 5.9 | high | no | CAPTURED | 14,471,633 | 32,195 |
| e1_01024_w3000 | 1024 | 3000 | 2.9 | high | no | CAPTURED | 14,449,649 | 15,368 |
| e1_02048_w3000 | 2048 | 3000 | 1.5 | high | no | CAPTURED | 14,731,713 | 7,962 |
| e1_04096_w3000 | 4096 | 3000 | 0.73 | high | no | CAPTURED | 14,445,617 | 4,000 |
| e1_08192_w3000 | 8192 | 3000 | 0.37 | high | no | CAPTURED | 14,450,873 | 2,038 |
| e5_16384_w3000 | 16384 | 3000 | 0.18 | high | no | CAPTURED | 14,458,945 | 1,007 |
| e5_32768_w3000 | 32768 | 3000 | 0.09 | high | no | CAPTURED | 14,447,801 | 496 |
| e2_08192_w1024 | 8192 | 1024 | 0.125 | high | no | CAPTURED | 9,317,713 | 2,038 |
| e2_08192_w08192 | 8192 | 8192 | 1.000 | high | no | CAPTURED | 27,920,273 | 2,031 |
| e2_08192_w16384 | 8192 | 16384 | 2.000 | high | no | CAPTURED | 49,207,362 | 2,015 |
| e3_02048_sqttdef | 2048 | 3000 | 1.5 | default | no | CAPTURED | 14,460,160 | 7,970 |
| e3_08192_sqttdef | 8192 | 3000 | 0.37 | default | no | CAPTURED | 14,448,184 | 2,055 |
| e3_08192_sqttmax | 8192 | 3000 | 0.37 | maximum | no | CAPTURED | 14,449,657 | 2,024 |
| e4_02048_sync1 | 2048 | 3000 | 1.5 | high | every replay | CAPTURED | 14,455,289 | 7,942 |
| e4_08192_sync1 | 8192 | 3000 | 0.37 | high | every replay | CAPTURED | 14,460,025 | 2,003 |
| e8_s8_d45000 | 128 | 100000 | 781 | high | no | **CAPTURED** | 270,162,595 | 28,090 |
| e8_s8_d52000 | 128 | 100000 | 781 | high | no | **CAPTURED** | 269,896,963 | 24,072 |
| e7_control_w100000 | 128 | 100000 | 781 | high | no | WINDOW_NOT_CLOSED | 0 | 24,568 |
| e7_unsat_w10000000 | 128 | 10000000 | 78,125 | high | no | WINDOW_NOT_CLOSED | 0 | 24,480 |
| e8_s8_d60000 | 128 | 100000 | 781 | high | no | WINDOW_NOT_CLOSED | 0 | 24,645 |

In all 22 sessions the probe reported **`probe_ok = true` with thousands to hundreds of
thousands of completed replays** — i.e. the GPU workload never failed. The three failures
are pure capture-controller outcomes.

## 3. The reproduced trigger

Rows `e7_*` and `e8_s8_d60000` are the same workload as `e8_s8_d45000/52000` (128 nodes,
window 100,000, 8 s of steady replay, ≈24,000–28,000 replays). The only difference is the
requested arm delay. Instrumenting the CLI log for `Successfully requested trace` gives
the **effective arm time**:

| session | requested delay | effective arm (from CLI start) | measured offset | verdict |
|---|---|---|---|---|
| e8_s8_d45000 | 45,000 ms | **60,391 ms** | **+15,391 ms** | CAPTURED |
| e8_s8_d52000 | 52,000 ms | **67,105 ms** | **+15,105 ms** | CAPTURED |
| e8_s8_d60000 | 60,000 ms | **never armed** (target exited first) | — | WINDOW_NOT_CLOSED |
| e7_control_w100000 | 60,000 ms | never armed | — | WINDOW_NOT_CLOSED |
| e7_unsat_w10000000 | 60,000 ms | never armed | — | WINDOW_NOT_CLOSED |

The offset is reproducible to ≈0.3 s across two runs of the same target. It is the time
between CLI process start and the moment the CLI starts its delay timer — which coincides
with the client reaching its initialised state (`Client reached POSTDEVICEINIT state` →
`Successfully updated config` → `Waiting to begin capture`), i.e. it tracks the **target's
own start-up cost**, not the CLI's.

Two consequences, both confirmed above:

1. **A window that never receives dispatches never closes** — and its *size is irrelevant*.
   Window 100,000 and window 10,000,000 behaved identically when the arm missed the
   dispatch phase. This is why the original F4 attempts with 3000 **and** 500 render ops
   failed the same way: window size was never the variable.
2. **Whether a capture succeeds is a race between the arm and the length of the target's
   dispatch-producing phase.** A long phase absorbs the offset; a short one does not.

## 4. Reconstructing the original F4 failures

From the retained session logs (`research/QTT-GRAPH-1.1-RGP/logs/`):

| backend | profiled generation | rel. capture |
|---|---|---|
| B1 official | 27.259 s | CAPTURED (255 MB) |
| F1 static_eager | 23.514 s | CAPTURED (263 MB) |
| F2 pred_graph | ≈21 s | CAPTURED (253 MB) |
| **F4 full_graph** | **9.146 s** (c03), 9.711 s (c02) | **FAILED** at 3000 *and* 500 ops |

`capture_session_qtt.sh` set `--rgp-auto-capture-delay 240000` and the target harness
busy-waited so that **codec frame ≈30 of the profiled generation** landed on
`CLI_start + 240 s` (`f4_full_graph_c03_target.log`: `SCHEDULE gen2 at t+198.6s
(frame30 ≈ T_arm+1.0)`). If the delay anchored at CLI start — the assumption — the arm
would land 1 s after frame 30, with ~197 frames (≈6 s) of generation remaining. With the
measured anchoring behaviour the arm instead lands a client-init latency later; for a
generation that lasts only 9.15 s, that is enough to push the arm to (or past) the end of
the generation. The CLI log shows exactly the expected signature: `Capturing` at
`0%` with no progress, then `Client disconnected` → `There was an error trying to collect
a trace` → `Profiling (RGP) trace failed with result: -2`.

This also explains the two observations that the "giant graph" theory could not:

- why **500** render ops failed just like **3000** (size-independent);
- why the F4 target's own record shows a **healthy, complete, 227-replay, 0-fallback**
  generation (`replays=227`, `fallbacks=0`) while the capture failed — the GPU work was
  fine, it simply finished before/while the trace was armed.

## 5. Answers to the mandated questions

1. **Is there a stable graph-size threshold?** — **No.** No failure at any node count from
   7 to 32,768 (4,682× span), including graphs whose replay duration matches F4.
2. **Does a window smaller than one replay fail more easily?** — **No.** Window/node ratio
   0.09, 0.125 and 0.18 (i.e. a window covering 9–18 % of a single replay) all captured.
3. **Does a window spanning a full replay close?** — **Yes.** Ratio 1.000 and 2.000 both
   captured (27.9 MB and 49.2 MB traces).
4. **Is the SQTT buffer size decisive?** — **No.** `default`, `high` and `maximum` all
   captured at 8192 nodes; trace sizes are dominated by the window, not the buffer.
5. **Do the RDP GUI and CLI differ?** — **Not tested in this mission** (see §7). All
   results here are CLI auto-capture; the GUI was used only to view traces in the prior
   session. No claim is made either way.
6. **Is this a real GPU execution failure or a capture-controller failure?** —
   **Capture-controller / scheduling.** The GPU workload completed in every session
   (`probe_ok`, replays recorded); failures produce **no trace and no GPU error**, only
   `result: -2` after the client disconnects.
7. **Can it be reproduced stably without running Qwen3-TTS?** — **Yes, but not by graph
   size — only by arm timing.** With `arm offset ≈ +15 s` and a dispatch-producing phase
   shorter than the offset, the failure is deterministic (3/3 with delay 60,000 ms and an
   8 s phase; 0/2 failures with delays 45,000/52,000 ms on the same phase).

## 6. Practical consequence

The F4 trace is not blocked by a toolchain limitation. It is blocked by a
harness-side timing assumption that is now measured:

> arm_time ≈ client_initialised + delay,  not  CLI_start + delay.

Correcting the alignment (measure the client-init latency per session, or simply arm
relative to a *long* dispatch-producing phase rather than a 9 s generation) removes the
failure mode. In this mission the F4 re-capture was **not** attempted because R2-01 did
not recover the bit-exact reference and the mission gates R2-04 on that recovery.

## 7. Limits of this report — stated explicitly

- **No real-model F4 trace was obtained here.** R2-04/R2-05 are BLOCKED by R2-01.
- **GUI vs CLI was not tested** (Q5). The prior session's GUI use was trace *viewing*, not
  capture; a GUI capture comparison remains open.
- **Node types were not obtainable** (`hipGraphNodeGetType` → `hipErrorInvalidValue`);
  the probe's node histogram is reported as UNAVAILABLE rather than inferred.
- The probe graphs are **homogeneous chains of elementwise kernels** (+ optional H2D copy
  nodes). They do not reproduce every property of a real model graph — they do, however,
  span node count, replay duration, window ratio, SQTT size and synchronisation, which is
  what the "too large" hypothesis depended on.
- The ≈15 s offset is target-dependent (it tracks client start-up). The *mechanism* is
  general; the *constant* is not — each target must have it measured.
- Three of the 22 sessions are deliberate failures (E7/E8 delay 60,000 ms). They are
  retained as the positive control for the trigger, not as capture results.

## 8. Evidence index

| artifact | path |
|---|---|
| minimal reproducer | `r2/scripts/large_graph_capture_probe.py` |
| capture driver + watchdog + arm instrumentation | `r2/scripts/r2_capture.ps1` |
| experiment phases | `r2/scripts/r2_sweep.ps1` |
| per-session machine-readable results | `r2/logs/capture_matrix.jsonl` |
| per-session CLI logs | `r2/logs/*_cli.log` |
| per-session target logs + probe JSON | `r2/logs/*_target.log`, `r2/logs/*_probe.json` |
| captured traces (large, not in git) | `r2/captures/*.rgp` + `SHA256SUMS` |
| original F4 failure evidence (unchanged) | `../logs/f4_full_graph_c0*_cli.log`, `..._target.log` |