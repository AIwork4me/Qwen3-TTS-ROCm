# R3-03 — Real Qwen3-TTS F4 GPU Timeline: what was obtained, what is provably real, what is not

**Mission:** QTT-GRAPH-1.2 / R3-03 · **Experiment:** `QTT-GRAPH-1.2-R3` · **Profile ID:** `QTT12-R3-F4-B-MID-1`

---

## 1. The captured profile

| Item | Value |
|---|---|
| File | `capture/raw/b_mid_1.rgp` |
| Bytes | **193,028,849** |
| SHA256 | **`88c8051d3da9161b6de054c91b1f4e95a2fe7481cb7bfe177c4458ec802cd0e2`** |
| Container | `AMD_RDF ` header v3 (verified by `r3_rgp_inspect.py`) |
| Capture | dispatch window **2000** dispatches, SQTT buffer `high`, interactive `c` trigger |
| Target process | PID recorded in `capture/target_full_graph_b_mid_1.json`; backend `full_graph` (F4) |
| Target output | **227 frames, EOS absent, codes SHA256 `7de7a0ea73da5dc788471d24f2b2410eb66c92f99c1410078476f3f9f6a4690f`** — byte-identical to the current reference |
| Target generation wall | 18.983 s (unprofiled formal median 18.6–19.1 s) |
| ROI | **the first 2000 dispatches of frame ~131** (one replay = 8,308 graph nodes, so the window covers ≈24 % of a single frame; see §4) |
| Second profile (mechanism smoke, 7 frames) | `capture/raw/smoke1.rgp`, 115,963,871 B, SHA256 `acd9b5ee08606404ba169ac507aff2ecbec63462acdeda019aa7b772c7b3e729` |

Index: `capture/F4_PROFILE_INDEX.json` · per-field availability: `capture/F4_KERNEL_TIMELINE_STATUS.csv` ·
frame-level ROI table: `capture/F4_REAL_MODEL_TIMELINE.csv`.

## 2. Proof that this is a real Qwen3-TTS F4 workload and not a synthetic trace

Five independent arguments, each from data:

1. **Process identity.** The trace was produced by a process that wrote `target_full_graph_b_mid_1.json` with
   the frozen workload (`vd_short`, seed 101, instruct `voice_description_v4_0`, bf16, SDPA-MATH).
2. **Computation identity.** That process's codes tensor hashes to the reference value `7de7a0ea…4690f` and
   produces 227 frames with no EOS — the same bytes as the 13-run reference matrix (R3-01). A synthetic
   workload cannot produce this hash.
3. **Execution-path identity.** The runtime statistics of the captured process record 227 `CUDAGraph.replay`
   calls (`graph_frames=227`, `replays=227`, `grow=0`, `fallbacks=0`), i.e. the real fused
   F4 graph was instantiated and replayed once per frame.
4. **Container inventory of model kernels.** `r3_rgp_inspect.py` finds **11,282** code-object kernel symbols in this
   trace, including **478 Cijk/Tensile (MIOpen GEMM)** kernels and 178 `amdhsa.kernels` metadata blobs.
   The synthetic large-graph trace of the previous mission (`v_007_w3000.rgp`, a pure PyTorch elementwise
   chain) contains **522** symbols, **3** metadata blobs and **zero** MIOpen/Tensile kernels. The model path is
   therefore visible in the container, not assumed.
5. **Timing identity.** The capture was armed 0.302 s after the controller's request and completed 2.4 s later
   **while the generation was running**; the generation then finished with its normal wall time.

## 3. What can and cannot be extracted without the GUI

| Required by the mission | Status | Detail |
|---|---|---|
| GPU kernel name | `NOT_AVAILABLE` | the container stores the code-object **inventory** (11,282 names), not the per-dispatch binding |
| Kernel start / end / duration | `NOT_AVAILABLE` | requires the GUI Event-timing export or an SQTT packet decoder; neither exists in the shipped CLI |
| Dispatch order / queue | `NOT_AVAILABLE` | same |
| Graph replay boundary | `PARTIAL` | 1 replay == 1 frame is proven by the runtime and the frame ticker; the in-trace marker is GUI-only |
| Frame boundary | `AVAILABLE` | `F4_REAL_MODEL_TIMELINE.csv` (host frame marks of the same run) |
| Dispatch count per replay | **AVAILABLE** | 8,308 nodes: 8,205 kernel + 103 memcpy (hipGraphGetNodes) |
| GPU busy interval | `PARTIAL` | frame-level GPU span from CUDA events; kernel-level union NOT_AVAILABLE |
| Inter-kernel gap / overlap | `NOT_AVAILABLE` | needs kernel start/end |
| HIP Graph launch API events | `NOT_AVAILABLE` | GUI-only stream |
| Hardware counters | `NOT_AVAILABLE` | `--rgp-counter-collection` not used (incompatible with the dispatch+SQTT capture used here) |

**Why:** `RadeonDeveloperPanelCLI 1.0.0` exposes no export subcommand (`--help=profiling` is reproduced in
R3-02 §1). The only CSV path is the RGP GUI action `Save Event timing CSV`. In this session the GUI could not
finish loading this 193 MB HIP capture: `RadeonGPUProfiler.exe b_mid_1.rgp` consumed 14.0 GB RSS and ~1560 s of
CPU over 6 minutes without leaving the loading state, while the bundled `samples/sample_profile.rgp` loads in
seconds. Force-killing the GUI then poisoned the CLI's driver session (R3-02 §5).

## 4. Frame-level ROI alignment (real data, inferred index)

Measured instants of the captured run (all wall-clock, from the controller's marks and the target's log):

| Instant | Value |
|---|---|
| CLI start | 15:43:26.039 |
| target `MODEL_READY` | +39.07 s (15:44:05) |
| `c` written (start +5 s into generation) | 15:44:09.782 |
| `Successfully requested trace` | 15:44:10.084 (**+0.302 s**) |
| trace completed / saved | 15:44:12.490 (**+2.406 s**) |
| generation end | 15:44:47.03 (wall 18.98 s) |

Projecting the arm instant onto the same run's per-frame host marks gives **frame 131** as the first frame at
or after the arm. One F4 replay is **8,308 graph nodes (8,205 kernel + 103 memcpy)**, measured directly with
`hipGraphGetNodes/hipGraphNodeGetType` on the live graph (`kernel_sequence/graph_nodes_f4.json`); the 2000-dispatch
window therefore covers **≈24 % of that single frame** (≈244 ms of SQTT-overhead time, ≈10 ms of nominal GPU
work), not several frames. The frame index is ±1 (classification), and this bound on the window is derived
from the measured node count, not assumed.

## 5. Manual extraction procedure (the remaining step, fully specified)

1. `taskkill /F /IM RadeonDeveloperPanelCLI.exe` — no CLI may hold the DevDriver router.
2. `RadeonGPUProfiler.exe "…\capture\raw\b_mid_1.rgp"`; wait until the title bar reads
   `b_mid_1.rgp – HIP – … – Radeon GPU Profiler – V2.7.1.13` (allow >10 min and ≥16 GB RAM for this trace).
3. Tab `EVENTS` → sub-tab `Event timing`.
4. Press the export button (`export_button_`, tooltip `Save Event timing CSV`) next to `Color by queue`; the
   dropdown `export_menu_button_` additionally offers SQTT / TTM / pipeline-binary exports.
5. Save the CSV, then run:
   ```python research/QTT-GRAPH-1.2/scripts/r3_rgp_csv_to_timeline.py events.csv \
       --out research/QTT-GRAPH-1.2/capture/F4_KERNEL_TIMELINE.csv \
       --json research/QTT-GRAPH-1.2/capture/F4_KERNEL_TIMELINE_STATS.json```
   The converter emits per-event start/end/duration, dispatch order, parent chain (graph launch → replay
   boundary), inter-event gaps, kernel-active union, overlap and the GPU-observed idle of the ROI.

The manual step is the *only* missing link; everything upstream (capture, identity, alignment, framing,
container validation) and downstream (conversion, statistics, figures) is automated in this pack.

## 6. Verdict

| Acceptance item (mission §6.2) | Verdict |
|---|---|
| From a real Qwen3-TTS process | **PASS** |
| From the real F4 execution path | **PASS** |
| Real HIP Graph instantiated and executed | **PASS** (227 replays recorded by the runtime) |
| Actual GPU kernel dispatch present | **PASS (container-level)** — 11,282 model kernel symbols; per-dispatch binding needs the GUI |
| Identifiable model generation kernels | **PASS (inventory)** — MIOpen/Tensile GEMM set, ATen set |
| Associable to a real frame/replay | **PASS at frame level** (ROI frames ~131–133, ±1) |
| Not an empty or synthetic trace | **PASS** (193 MB, 178 metadata blobs vs 3 in the synthetic control) |
| Current reference not changed by instrumentation | **PASS** (codes hash identical, 227 frames, no EOS) |
| **Full kernel-level timeline CSV** | **NOT OBTAINED — blocked by the toolchain (no headless export; GUI load failure)** |