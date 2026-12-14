# RGP Capability Report — Windows Native HIP GPU Profiling (QTT-GRAPH-1.1-RGP / RGP00+RGP01)

Date: 2026-12-14. All statements below are backed by logs and files in this directory
(`raw/`, `screenshots/`, `data/`, `scripts/`, `logs/`).

## Verdict

**Windows Native HIP applications ARE profilable at the GPU hardware level on this
platform with AMD Radeon GPU Profiler (RGP) — including HIP Graph capture/replay
workloads.** The earlier Kineto failure (no GPU kernel activity export in the
PyTorch/ROCm Windows stack) does NOT extend to the AMD developer toolchain.

## Toolchain qualification (RGP00)

| Item | Value |
|---|---|
| Suite | Radeon Developer Tool Suite 2026-10-02-1872 (RGP v2.7.1.13) |
| Source | https://gpuopen.com/rdts-windows/ (official GPUOpen direct download) |
| Zip SHA256 | `128fdebb889d1fda1d04ba9e4792fbef1b18c086b4e901642262653a7a53917e` |
| Executables verified | RadeonDeveloperPanel.exe, RadeonDeveloperPanelCLI.exe, RadeonDeveloperService.exe, RadeonDeveloperServiceCLI.exe, RadeonGPUProfiler.exe |
| `RadeonDeveloperPanelCLI --version` | `RadeonDeveloperPanelCLI 1.0.0` |
| GPU | AMD Radeon RX 7900 XTX (Family 91 / gfx1100, Device ID 744C rev C8) |
| Driver | Adrenalin packaging 26.20.29.02-261116a-206168C (26.11.2, 2026-11-16) = sealed `32.0.32029.2010` — unchanged, no driver was upgraded |
| GPU timestamp frequency | 100 MHz (GPU event timing supported) |
| Runtime | PyTorch 2.12.0+rocm7.14.1, HIP 7.14.60850 (unchanged) |

Operational notes:
- `RadeonDeveloperService.exe` must NOT be running while the CLI captures: with RDS up,
  the CLI fails with `Failed to create router`; standalone the CLI hosts its own DevDriver
  router and everything works. A running RadeonGPUProfiler GUI (or an un-killed CLI
  survivor) causes the same failure — sessions now kill by image name and verify zero
  survivors (see `scripts/capture_session_qtt.sh`).
- The ETW warning (`AddUserToGroup.bat`) was NOT resolved (no admin taken) and does not
  block HIP dispatch capture; it only affects DX12 signal/wait naming.
- The HIP runtime connects to the CLI's DevDriver router automatically at HIP init
  (`Client connected [xxxx HIP]` in the CLI log). No launcher/injection needed.

## Minimal probe (RGP01)

Target: `scripts/rgp_probe.py` (PR #7 `minimal_hip_graph_demo.py` pattern: ~300
microsecond-scale PyTorch micro-ops in `tiny_chain`, BF16, [1,64]; mode `eager` or
`graph`). Capture: `scripts/capture_session.sh` — CLI started BEFORE the python target,
auto-capture `dispatch:1:3000` with `--rgp-render-op-count 3000`, SQTT buffer high,
arm delay 46 s (anchor: CLI process start — verified by mtime arithmetic on two
independent sessions).

| File | Size | Content |
|---|---|---|
| `raw/minimal_eager_c02.rgp` | 27,979,825 B | 3000-dispatch window inside eager steady loop |
| `raw/minimal_hip_graph_c02.rgp` | 49,038,793 B | 3000-dispatch window inside graph replay loop |

Verified inside the real RGP GUI (v2.7.1.13) on this machine:

1. **Files parse**: both traces open (title bar `*.rgp - HIP - Radeon GPU Profiler`).
2. **API = HIP** (title bar and CLI log `Client connected [6257 HIP]`).
3. **GPU = RX 7900 XTX** (Overview → System information; System activity diagram).
4. **Real GPU compute dispatches present**: Overview → Event statistics per-kernel-type
   counts; Events → Event timing ordered event table (`CmdBarrier`, kernels, DMA copies).
5. **GPU Event Timing present**: Event timing detail pane shows Start/End/Duration per
   event (e.g. CmdBarrier 0.867 µs); System activity shows µs command-buffer timeline.
6. **Wavefront activity present**: Events → Wavefront occupancy pane renders per-shader-
   engine (SE0–SE5) wavefront occupancy for the captured window.
7. **Graph replay internals ARE visible**: the graph-mode trace shows the SAME per-kernel
   counts as eager mode for the same number of `tiny_chain` executions (≈427–428 per
   kernel type; add 855 ≈ 2/iteration), i.e. **every kernel executed inside
   `hipGraphLaunch` replay is captured with full `at::native::…` identity** — plus
   `__amd_rocclr_copyBuffer` × 9 (the per-iteration input `copy_`).
8. **No trace truncation** observed at 3000 dispatches / high SQTT buffer (RGP showed no
   truncation flag; profile durations 31.5 ms eager / 10.8 ms graph windows complete).

Headline contrast (same computation, same window dispatch count):

| Metric | eager | graph replay |
|---|---|---|
| Profile window duration (GPU time) | 31,527.022 µs | 10,781.991 µs |
| GPU idle | 80.39 % | 41.85 % |
| RGP boundness assessment | "The application is CPU bound" | "The application is CPU bound" |
| Profiling overhead (video memory) | 8.01 MB | 8.03 MB |

(Kernel-count details in `data/probe_event_statistics.md`.)

## Capture-side facts that must be disclosed (RGP04 relevance)

- The capture pipeline **forces GPU clocks to peak** at arm time (CLI log:
  `Successfully set clocks to peak`). Profiles are therefore NOT taken at stock clocks.
- `--rgp-auto-capture dispatch:1:N` alone captures only ONE dispatch; the effective
  window size is controlled by `--rgp-render-op-count N` (empirically established).
- The interactive `c` trigger cannot be driven through pipe stdin (console-API input
  only); headless automation uses `--rgp-auto-capture` + delay (anchored at CLI start).

## Structured data access

RGP 2.7 has NO File→Export CSV. Structured data in this pack is extracted through
UIAutomation from the real RGP GUI (no fabrication):
- Overview "Event statistics" table → per-kernel-type counts (`data/…overview_dump…`).
- Events → Event timing tree → ordered event rows with full kernel names
  (`data/…event_rows…`); per-event Duration/Start/End read from the detail pane
  (row-selection does not refresh the pane programmatically — see limitations).
- Screenshots of every evidence view (`screenshots/`).

## What this proves for the mission

RGP01's acceptance questions are answered YES (items 1–8 above). RGP02 proceeds on the
real Qwen3-TTS backends (see `GPU_PROFILING_REPORT.md`).

## Known capture limitation (failure-layer documentation, RGP06 style)

**Dispatch-mode SQTT capture does not close its window over giant per-frame HIP graphs.**
Repro (2026-12-14, suite 2026-10-02-1872, driver 32.0.32029.2010):

- WORKS: probe graph (~7 nodes/replay, one replay per ~2.5 ms iteration),
  `--rgp-capture-mode dispatch --rgp-auto-capture dispatch:1:3000 --rgp-render-op-count 3000`
  → window closes in ~4 s, 49 MB trace with per-kernel identity inside the replay.
- FAILS: Qwen3-TTS `full_graph` backend (one graph per codec frame; ~7,000+ nodes/frame,
  ~40 ms/frame): identical flags with 3000 (f4_full_graph_c02) and 500 (f4_full_graph_c03)
  render ops → `"[Status] Capturing" 0%` until the client exits →
  `"There was an error trying to collect a trace" / "Failed to abort trace"` /
  `Profiling (RGP) trace failed with result: -2`. The GPU workload itself is healthy
  (227 replays/frame-accurate, 0 fallbacks, bit-identical within session; CLI logs
  `logs/f4_full_graph_c02_cli.log`, `…_c03_cli.log`).
- Frame-mode auto-capture (`--rgp-auto-capture frame:30`, with or without
  `--rgp-capture-mode default`) **hangs the CLI at startup on this system** — it never
  reaches "Profiling (RGP) feature enabled", reproduced with no target running
  (`logs/cli_test_frame.log`, `logs/cli_test_frame2.log`).
- Net: the real-model F4 (full-graph) .rgp trace is UNAVAILABLE on this toolchain; the
  probe graph trace proves graph-internal visibility, and the F4 runtime records prove
  the replay mechanics (see GPU_PROFILING_REPORT.md).

Minimal repro program: any HIP graph with thousands of nodes replayed in a loop under
the CLI dispatch-mode capture (vs. the working 7-node probe graph). This is a
driver/tool window-closing limitation, not a capture-authorization or graph-visibility
limitation.
