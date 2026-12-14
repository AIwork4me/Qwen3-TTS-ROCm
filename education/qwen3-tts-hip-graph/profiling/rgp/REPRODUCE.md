# Reproduce — RGP GPU profiling on Windows Native HIP (RX 7900 XTX)

Everything below runs WITHOUT admin, from the repository root
`C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm` (paths in the scripts are absolute;
adjust `SUITE`/`R`/`REPO` at the top of each script if your layout differs).

## 0. Toolchain

```powershell
# official suite zip (no installer needed; unpack only)
# https://gpuopen.com/rdts-windows/  -> RadeonDeveloperToolSuite.exe (~424 MB)
# sha256: 128fdebb889d1fda1d04ba9e4792fbef1b18c086b4e901642262653a7a53917e
mkdir rgp-suite-dl; cd rgp-suite-dl
curl -L -o RadeonDeveloperToolSuite.exe "https://gpuopen.com/rdts-windows/"
sha256sum RadeonDeveloperToolSuite.exe
unzip -q -o RadeonDeveloperToolSuite.exe -d extracted/
cd extracted/RadeonDeveloperToolSuite-2026-10-02-1872
./RadeonDeveloperPanelCLI.exe --version
./RadeonDeveloperPanelCLI.exe --system-info     # must list "AMD Radeon RX 7900 XTX"
```

CRITICAL: **do not start `RadeonDeveloperService.exe`**, and close any
RadeonGPUProfiler GUI / previous CLI before capturing — all of them hold the
DevDriver router and the CLI fails with `Failed to create router`.

## 1. Minimal probe (eager vs HIP graph)

```bash
bash research/QTT-GRAPH-1.1-RGP/scripts/capture_session.sh eager 46000 3000 minimal_eager_cNN
bash research/QTT-GRAPH-1.1-RGP/scripts/capture_session.sh graph 46000 3000 minimal_hip_graph_cNN
```

Mechanics (see `scripts/capture_session.sh`): the CLI is started FIRST
(`--rgp-auto-capture dispatch:1:3000 --rgp-render-op-count 3000
--rgp-auto-capture-delay 46000 --rgp-sqtt-buffer-size high`), then the probe python
starts and connects automatically. Delay anchors at **CLI process start** (verified via
capture-file mtime arithmetic); the probe spends its first ~45 s on import/init/silent
window so the 3000-dispatch capture window opens inside the steady loop. Verify inside
RGP GUI: both traces show HIP API, per-kernel Event statistics, Event timing, Wavefront
occupancy; the graph trace must show the SAME per-kernel counts as eager **inside the
replay window** — the RGP01 proof that `hipGraphLaunch` internals are captured.

Note: `--rgp-auto-capture dispatch:1:N` alone captures ONE dispatch; pass
`--rgp-render-op-count N` for an N-dispatch window (empirical requirement).

## 2. Qwen3-TTS backend profiling (RGP02)

```bash
# backend: official | static_eager | pred_graph | full_graph
# args:    <backend> <capture_id> <render_ops> [delay_ms] [sqtt] [capture_mode] [auto_spec]
bash research/QTT-GRAPH-1.1-RGP/scripts/capture_session_qtt.sh official      b1_official_cNN      6000 240000 default dispatch
bash research/QTT-GRAPH-1.1-RGP/scripts/capture_session_qtt.sh static_eager  f1_static_eager_cNN  6000 240000 default dispatch
bash research/QTT-GRAPH-1.1-RGP/scripts/capture_session_qtt.sh pred_graph    f2_predictor_graph_cNN 6000 240000 default dispatch
# full_graph: dispatch-mode windows do NOT close on the giant per-frame graph
# (see RGP_CAPABILITY_REPORT.md); frame-mode hangs the CLI — F4 trace unavailable.
```

Mechanics: CLI arms at CLI_start+delay in a dispatch-silent zone; the harness
(`scripts/rgpqtt_backend.py`) loads the model, runs a warmup generation whose runtime
counter poller measures the decode phase, then schedules the profiled generation so the
capture trigger lands near codec frame 30 of `vd_short`/seed 101. Each session writes
`logs/<id>_record.json` (bit-exactness vs frozen PR#7 hashes, replays, fallbacks,
scheduler data, poller samples). 6000-dispatch windows ≈ 60–263 MB per trace.

## 3. Verification inside the RGP GUI

Open the .rgp in `RadeonGPUProfiler.exe` (async load; wait for the title bar). Verify:
HIP API, RX 7900 XTX, Event statistics counts, Event timing table, Wavefront occupancy,
and (for graph backends) kernel identity inside the replay window. Structured extraction
(via UIAutomation against the real GUI, no admin):

```powershell
powershell -File research/QTT-GRAPH-1.1-RGP/scripts/uia_tab.ps1 EVENTS        # select Events tab
powershell -File research/QTT-GRAPH-1.1-RGP/scripts/uia_tab.ps1 "Event timing"
powershell -File research/QTT-GRAPH-1.1-RGP/scripts/uia_dump_text.ps1 <title-substr> > overview_dump.txt
powershell -File research/QTT-GRAPH-1.1-RGP/scripts/uia_sample_visible.ps1 <out.txt> <title-substr>
powershell -File research/QTT-GRAPH-1.1-RGP/scripts/shot_printwindow.ps1 <out.png> "Radeon GPU Profiler"
```

(UIA cannot page RGP's virtualized event tree and row-selection does not refresh the
detail pane — the visible-row sample + Overview statistics are the automation-reachable
surface; everything else stays as raw .rgp + screenshots.)

## 4. Bit-exactness gate

`scripts/clean_reference_check.py` runs two no-CLI `vd_short` seed-101 generations and
compares hashes against the frozen PR#7 reference (`6fdf7831…`/`6c18ca46…`, 217 frames).
**A profiling session whose record does not match the reference hashes is not valid
formal evidence** — it is labeled STRUCTURE-ONLY (see GPU_PROFILING_REPORT.md).

## 5. R2 — reference recovery and the large-graph reproducer (2026-12-14)

Everything below is admin-free and lives in `r2/`.

### 5.1 Reference recovery check (one backend, one fresh process)

```powershell
# from the repository root; backend in official|static_eager|pred_graph|full_graph
.\.venv\Scripts\python.exe research\QTT-GRAPH-1.1-RGP-R2\scripts\r2_reference_check.py ```
```
  --backend official --tag c01
```

Writes `logs/ref_<backend>_<tag>.json` with codes/PCM SHA256, frames, EOS, replays,
fallbacks and the sampling configuration actually in force. Two independent processes per
backend are the minimum evidence bar. Run `r2_run_reference.ps1` for the full 4×2 matrix.

### 5.2 Node counts, queried (no profiler, no model)

```powershell
.\.venv\Scripts\python.exe research\QTT-GRAPH-1.1-RGP-R2\scripts\large_graph_capture_probe.py ```
```
  --nodes 8192 --silent 0.2 --settle 0.2 --iters 50 --out logs\cal_8192.json
```

The probe obtains a genuine `hipGraph_t` via `torch.cuda.CUDAGraph(keep_graph=True)` and
reports `hipGraphGetNodes`/`hipGraphGetEdges` counts. Node **types** are reported
UNAVAILABLE because `hipGraphNodeGetType` returns `hipErrorInvalidValue` on this HIP build.

### 5.3 One capture session (watchdog + arm measurement)

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File research\QTT-GRAPH-1.1-RGP-R2\scripts\r2_capture.ps1 ```
```
  -Tag my_run -Nodes 8192 -Window 3000 -Sqtt high -Steady 25 -DelayMs 60000
```

Records verdict (CAPTURED / WINDOW_NOT_CLOSED / TARGET_FAILED), trace size + SHA256, probe
replay count, and the **measured effective arm offset**. Note: the effective arm is
`client_init + delay`, not `CLI_start + delay` — see
`LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md` before scheduling a capture against a short
dispatch phase.

### 5.4 Full experiment matrix

```powershell
foreach ($p in 'E1','E2','E3','E4','E5','E7') { ```
```
  powershell -NoProfile -ExecutionPolicy Bypass -File research\QTT-GRAPH-1.1-RGP-R2\scripts\r2_sweep.ps1 -Phase $p }
```

Appends every session to `r2/logs/capture_matrix.jsonl`. `E7` contains the deliberate
failures used as the arm-timing positive control — a non-engineer rerun will reproduce
`WINDOW_NOT_CLOSED` there by design.
