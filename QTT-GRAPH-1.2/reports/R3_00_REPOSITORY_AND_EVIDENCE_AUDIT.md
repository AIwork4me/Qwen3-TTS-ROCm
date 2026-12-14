# R3-00 — Repository, Environment and Evidence Audit

**Mission:** QTT-GRAPH-1.2 — Real Model GPU Timeline, Hardware Acceleration Attribution & Scientific Closure
**Experiment ID for this mission:** `QTT-GRAPH-1.2-R3` (per-attempt tags `QTT12-R3-<stage>-<n>`)
**Audit executed:** 2026-12-14 15:29–15:55 Asia/Shanghai, before any measurement of this mission.
**Host:** `C:\Users\Rocm\Desktop\Qwen-TTS`.

---

## 1. Repository state (before this mission's changes)

| Item | Value |
|---|---|
| Repository root | `C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm` |
| HEAD | `8b53e1782af1bb4f0902f93154de6de960c21bf0` |
| Branch | `research/qtt-graph-1.1-bit-exact-native-pytorch` |
| Working tree | **clean for tracked files** — `git diff` = 0 bytes, `git diff --cached` = 0 bytes |
| Untracked | `research/QTT-GRAPH-1.1-RGP/`, `research/QTT-GRAPH-1.1-RGP-R2/` (the R1/R2 working packs, never committed) |
| Remotes | **none configured in this clone** (`git remote -v` is empty); published work went through the GitHub API / `gh` |
| Bundle | `environment/repo_allrefs.bundle` (32,833,093 B, all refs) |
| Diff archive | `environment/git_diff.patch` (0 B), `git_status.txt`, `git_log.txt`, `git_branches.txt` |

### 1.1 Pull-request topology (verified through the GitHub API)

| PR | State | Head branch | Head commit | Relation |
|---|---|---|---|---|
| #6 | **MERGED** | `research/qtt-graph-1.1-bit-exact-native-pytorch` | `8b53e17` | the sealed 1.1-S result; the local HEAD is this commit |
| #7 | OPEN | `research/qtt-graph-1.1-publication-evidence` | `d695edc` | education/publication pack; **descendant of `8b53e17`** |
| #9 | OPEN (draft) | `research/qtt-graph-1.1-rgp-profiling` | `5df2271` | RGP/R2 pack; **child of `d695edc`**, therefore #9 *contains* #7 |
| #8 | OPEN | `research/qtt-graph-1.2-windows-gfx1151` | — | different GPU (gfx1151); out of scope here |

Dependency conclusion: **PR #9 = PR #7 + one RGP commit**. Neither is merged. This mission delivers into PR #9
(draft), as instructed, and does **not** merge #7 or #9.

```
8b53e17 (PR #6, merged, local HEAD)
   +-- d695edc (PR #7 head)
          +-- 5df2271 (PR #9 head)   <-- delivery target for QTT-GRAPH-1.2-R3
```

---

## 2. Evidence inventory and preservation

### 2.1 R1/R2 evidence (pre-existing, verified)

`research/QTT-GRAPH-1.1-RGP-R2` — **188 files, 835,308,245 bytes**; SHA256 inventory produced by
`scripts/r3_manifest.py` into `reports/R2_EVIDENCE_INVENTORY.json` and `reports/R2_SHA256SUMS.txt`.

| Class | Content | Status |
|---|---|---|
| Reports | `REFERENCE_RECOVERY_REPORT.md`, `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md`, `AMD_RGP_TOOLCHAIN_ISSUE.md`, `MISSION_STATE.json`, `README.md` | present |
| Raw RGP traces | 19 `.rgp` files, 14.4 MB – 270.2 MB each | present, hashed |
| Capture ledger | `logs/capture_matrix.jsonl` (22 sessions) | present |
| Reference records | 11 x `logs/ref_*.json` | present |
| CLI + target logs | `logs/*_cli.log`, `logs/*_target.log` | present |
| Model hash list | `logs/model_hashes.txt` (34 files) | present |
| Git bundle | `C:\Users\Rocm\Desktop\Qwen-TTS\_R2_BACKUP\Qwen3-TTS-ROCm_allrefs.bundle` (32.8 MB) | present |

### 2.2 Local/remote preservation state

* **Local:** complete (R2 pack + bundle + this mission's tree).
* **Remote:** the R2 pack was published through PR text / release assets, **not** as files in the branch
  (branch `5df2271` contains zero paths under `research/QTT-GRAPH-1.1-RGP`). Large `.rgp` binaries are
  therefore **not** byte-verifiable from git; remote re-verification of the R2 traces is **NOT DONE**
  (recorded again in R3-10 with its exact status).

---

## 3. The "11 vs 12" accounting discrepancy — resolved

The mission asks why two rounds of B1/F1/F2/F4 plus four diagnostics reported **11** experiments and not 12.

**Answer: the fourth diagnostic (D3) never produced a result.**

| Component | Count | Evidence |
|---|---|---|
| Matrix: 4 backends x 2 cold processes | 8 | `logs/ref_*_c01.json`, `ref_*_c02.json` |
| Diagnostics D1 (MIOpen user DB restored) | 1 | `ref_static_eager_D1_miopen_db_restored.json` |
| Diagnostics D2 (hipRTC shim removed) | 1 | `ref_static_eager_D2_no_hiprtc_shim.json` |
| Diagnostics D4 (MIOpen cache disabled) | 1 | `ref_static_eager_D4_cache_disabled.json` |
| Diagnostics D3 (`MIOPEN_FIND_MODE=IMMEDIATE`) | **0** | `diag_D3_find_immediate.log`: `miopenStatusUnknownError`; the run aborted before producing a generation |
| **Total result files** | **11** | directory listing of `logs/ref_*.json` |

The arithmetic is `8 + 3 = 11`; the *designed* matrix was 12 and one cell is structurally empty, not lost. This
mission replaces the accounting with a machine-readable ledger (`capture/capture_attempts.jsonl`,
`benchmarks/*.csv`) in which every planned cell must have a row with an explicit verdict.

---

## 4. B1 / F1 / F2 / F4 — what the code actually does (read from source, not inferred from names)

Source of truth: `research/QTT-GRAPH-1.0/qtt/core.py` (`GraphRuntime`, `TalkerStepRunner`,
`PredictorRunner`), `scripts/bench_h2h.py` (`run_one`), `research/QTT-GRAPH-1.1-S/scripts/bench_ablation.py`.

| Mode | Backend string | Implementation (verified in source) |
|---|---|---|
| **B1** | `official` (`rt=None`) | The untouched HuggingFace `generate()` path: dynamic cache, per-step Python `_sample` loop, eager talker forward, eager nested `code_predictor.generate()` |
| **F1** | `static_eager` | Same computation as F4 but **no capture**: bucket-width `StaticCache`, device-built 4-D additive mask, predictor executed through `PredictorRunner.run_eager` (fresh `DynamicCache` per frame), talker step via `TalkerStepRunner.step_eager` |
| **F2** | `pred_graph` | Only the **nested predictor frame** (16 decode steps) captured into one HIP graph and replayed; the talker loop stays the official HF loop (`tk.forward` per frame) |
| **F4** | `full_graph` | **Predictor frame + one talker decode step captured in ONE graph** (`TalkerStepRunner.build()` -> `capture_graph(self.step)`), replayed once per frame by `GraphRuntime._loop`; token sampling/stopping stays host-side (`_draw`) |

Configuration differences that matter: all graph modes use `step_attention='auto' -> 'official'` (the exact
official attention), bucket capacity from `_capacity()` (initial 160 frames -> bucket 256 for the frozen
workload) and `exact_max_cap=2048`. None of them changes the model weights, the sampling parameters or the stop
criterion.

---

## 5. Environment fingerprint (captured before measurement)

Full record: `environment/environment_fingerprint.json`.

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX, gfx1100, 48 CU, 24,560 MB reported, driver **32.0.32029.2010** |
| OS | Windows 11, 10.0.26300.10251 |
| HIP runtime | `C:\Windows\System32\amdhip64_7.dll` 10.0.3686.0, SHA256 `e0681cab...12f2f7`; `torch.version.hip = 7.14.60850` |
| PyTorch | 2.12.0+rocm7.14.1 (git `098172ed`), Python 3.12.16 |
| transformers / tokenizers / numpy | 4.57.3 / 0.22.2 / 2.5.5 |
| RGP suite | RadeonDeveloperToolSuite-2026-10-02-1872: `RadeonGPUProfiler.exe` 2.7.1.13 (SHA256 `e9a76dce...d700dac1`), `RadeonDeveloperPanelCLI.exe` v3.5.1.13 (SHA256 `4b1fc3d2...4959f1`) |
| Model snapshot | 37 files, 9,746,696,384 B; aggregate SHA256 inside the fingerprint (`model_snapshot.aggregate_sha256`) |
| TDR settings | `TdrDelay` / `TdrDdiDelay` / `TdrLevel` all **UNSET** (driver defaults) — nothing was disabled or changed |

---

## 6. Known CI failure — verified pre-existing and isolated

* Every `ci` run in the repository history ends in **failure**, including runs on branches that contain none of
  this mission's files (run 49233968673 on `research/qtt-graph-1.1-rgp-profiling`, and the
  `research/qtt-graph-1.2-windows-gfx1151` runs produced by another host).
* The failing job is `test (3.12)` and the failing **step is the first one, `ruff check .`** — not a Python 3.12
  runtime problem and not a test failure. Jobs 3.10/3.11 run the same lint-free path.
* Local reproduction: `ruff check .` -> **572 findings** (255 auto-fixable) spread over `research/` and
  `scripts/` (`RUF100` unused noqa, `SIM102` nested if, `E402`, ...) — repo-wide and pre-existing.
* Classification: **unrelated to this mission's science and NOT bounded** (572 findings in research code this
  mission must not rewrite). It is therefore **isolated**; it cannot block a GPU experiment because CI is
  CPU-only (`runs-on: ubuntu-latest`). This mission's own files are verified `ruff`-clean in R3-10.
* No test was deleted, skipped or weakened, and no workflow file was modified.

---

## 7. What this mission adds to the tree

```
research/QTT-GRAPH-1.2/
+-- README.md
+-- environment/      fingerprint, git bundle, diff/status archives
+-- reference/        CURRENT_REFERENCE_MANIFEST.json, FRAME_LEVEL_COMPARISON.csv, runs/
+-- capture/          rgp_capture_controller.py, r3_capture_driver.py, raw/*.rgp, capture_attempts.csv
+-- benchmarks/       B1_F1_F2_F4_RAW_BENCHMARK.csv, statistics, instrumented frame/op timelines
+-- kernel_sequence/  KERNEL_SEQUENCE_COMPARISON.csv, KERNEL_SEQUENCE_DIFF.json
+-- attribution/      GPU_TIME_BREAKDOWN.csv, ACCELERATION_ATTRIBUTION.csv, ablations
+-- transferability/  HIP_GRAPH_OPTIMIZATION_TRANSFERABILITY.md
+-- amd_toolchain/    AMD_RGP_TOOLCHAIN_ISSUE.md (updated), reproducer, logs
+-- article_evidence/ figures (SVG/PNG/CSV) + captions
+-- tests/            automated checks over the delivered evidence
+-- reports/          R3_00 ... R3_10 reports, SHA256SUMS
```

Nothing outside `research/QTT-GRAPH-1.2/` is modified except the commit pushed to
`research/qtt-graph-1.1-rgp-profiling` (PR #9). The frozen 217-frame reference (codes `6fdf7831...5f99d`) is
**not** touched, not overwritten and not redefined.

---

## 8. Verdict

| Audit item | Verdict |
|---|---|
| Repository state captured and preserved | **PASS** |
| R1/R2 evidence inventoried with SHA256 | **PASS** (188 files, 835 MB) |
| PR #7 / #9 dependency established | **PASS** (#9 contains #7 contains #6) |
| B1/F1/F2/F4 implementation identified from source | **PASS** |
| 11-vs-12 discrepancy explained | **PASS** (D3 produced no result) |
| CI failure verified pre-existing and isolated | **PASS** (ruff, 572 findings, CPU-only job) |
| Environment frozen before measurement | **PASS** (no driver/ROCm/PyTorch/weight change; TDR settings untouched) |
