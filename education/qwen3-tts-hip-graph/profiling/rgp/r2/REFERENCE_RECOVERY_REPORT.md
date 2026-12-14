# Reference Recovery Report — QTT-GRAPH-1.1-RGP-R2 / R2-01

**Verdict: REFERENCE_NOT_RECOVERED**

The frozen bit-exact reference (217 codec frames, natural EOS, codes
`6fdf7831…5f99d`, PCM `6c18ca46…1a469f`) could **not** be reproduced after a
normal Windows restart. All four backends, each in two independent fresh
processes, produce the *same* non-reference output (227 frames, no EOS,
codes `7de7a0ea73da…`, PCM `1327c65c55ee…`) deterministically.

Per the mission rule, large-scale Qwen3-TTS RGP capture is therefore **not**
performed (R2-04/R2-05 are BLOCKED); only bounded diagnostics were run.

---

## 1. Protocol and preconditions

| Item | Value |
|---|---|
| Restart | normal Windows restart, shutdown 2026-12-14 14:13:04 (Kernel-General id 13), boot **14:13:34** |
| First reference process | 14:20:10 (≈6.5 min after boot) |
| Competing GPU work | none — no python/ROCm consumer besides the test; no RDS, no RGP GUI, no RDP CLI attached |
| Profiler attachment to reference runs | **none** (no CLI, no service, no GUI) |
| Driver | 32.0.32029.2010 (2026-11-18) — unchanged, not reinstalled |
| TdrDelay / TdrDdiDelay / TdrLevel | **not set** (defaults; nothing disabled — verified in registry) |
| PyTorch / HIP | 2.12.0+rocm7.14.1 / 7.14.60850 |
| MIOpen | 3.5.2 (`backends.cudnn.version()` = 3005002) |
| GPU | RX 7900 XTX, gfx1100, 48 compute units, 23.98 GiB — **identical to the sealed fingerprint** |

Reference runs use `research/QTT-GRAPH-1.1-RGP-R2/scripts/r2_reference_check.py`
— one backend per process, exactly one generation, frozen workload:
`vd_short` (text `casting_short_vd` with the v1.8.0 pronunciation dictionary,
voice description `voice_description_v4_0`), seed 101, BF16, official SDPA
MATH, official checkpoint-default sampling.

## 2. Results (2 independent processes per backend)

| run | backend | frames | EOS | codes sha256(16) | pcm sha256(16) | bit-exact | wall s | replays | fallbacks |
|---|---|---|---|---|---|---|---|---|---|
| official_c01 | B1 (official) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 36.009 | n/a | 0 |
| official_c02 | B1 (official) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 32.152 | n/a | 0 |
| static_eager_c01 | F1 (static_eager) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 28.526 | 0 | 0 |
| static_eager_c02 | F1 (static_eager) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 29.670 | 0 | 0 |
| pred_graph_c01 | F2 (pred_graph) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 21.530 | 227 | 0 |
| pred_graph_c02 | F2 (pred_graph) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 21.604 | 227 | 0 |
| full_graph_c01 | F4 (full_graph) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 18.869 | 227 | 0 |
| full_graph_c02 | F4 (full_graph) | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | no | 20.160 | 227 | 0 |

**Reference:** 217 frames, EOS present, codes `6fdf78311d57e67a`, PCM `6c18ca46a05a1cf6`.

Distinct codes hashes across all 11 runs (8 matrix + 3 diagnostics): **1**.
Distinct PCM hashes: **1**. Frames: **227 in every run**. EOS: **0 in every run**.

Two consequences worth stating explicitly:

1. The drift is **backend-independent** — B1, F1, F2 and F4 all produce the same
   bytes. F1/F2/F4 remain bit-identical *to each other* and to B1, exactly as in
   the sealed result; only the shared model-environment trajectory differs from
   the frozen reference. The graph capture machinery is therefore not implicated.
2. The drift is **deterministic across independent processes**, not random. It is
   a stable environment state, not sampling noise.

## 3. Sampling configuration actually in force (verified, not assumed)

```json
{"do_sample": true, "temperature": 0.9, "top_p": 1.0, "top_k": 50,
 "repetition_penalty": 1.05, "num_beams": 1,
 "subtalker_dosample": true, "subtalker_temperature": 0.9,
 "subtalker_top_p": 1.0, "subtalker_top_k": 50,
 "max_new_tokens": 8192}
```

This is identical to the sealed `generation_config.json` and to the documented
reference sampling. Attention platform probe per run:
`{"hip": "7.14.60850", "fused_disabled": true, "flash_enabled": false,
"mem_efficient_enabled": false, "math_enabled": true}` — identical to the
reference platform.

## 4. Bounded diagnostics (one variable per fresh process, F1 backend)

| id | variable changed | frames | EOS | codes sha256(16) | result |
|---|---|---|---|---|---|
| D0 | none (control, from §2) | 227 | 0 | `7de7a0ea73da5dc7` | DRIFT |
| D1 | restored pre-clearing MIOpen user DB (`gfx1100_48.ukdb` → `%USERPROFILE%\.cache\miopen`) | 227 | 0 | `7de7a0ea73da5dc7` | DRIFT — MIOpen user DB **not** the cause |
| D2 | `HIPRTC_COMPILE_OPTIONS_APPEND` removed (user-level var pointing at third-party MIOpen header shims) | 227 | 0 | `7de7a0ea73da5dc7` | DRIFT — hipRTC shims **not** the cause |
| D3 | `MIOPEN_FIND_MODE=IMMEDIATE` | — | — | — | **cannot run**: `miopenStatusUnknownError` in `conv1d` (recorded, not a result) |
| D4 | `MIOPEN_DISABLE_CACHE=1` | 227 | 0 | `7de7a0ea73da5dc7` | DRIFT — MIOpen cache **not** the cause |

D3's failure is itself informative: MIOpen's immediate (benchmarking) find path
is broken on this box, so solver choice here is *not* being re-benchmarked at
run time. That removes "post-TDR clocks changed the benchmarked solver" as a
mechanism, which the earlier working hypothesis in `ENVIRONMENT.md` assumed.

## 4b. Model snapshot fingerprint (SHA256, 34 files)

Computed after the restart; the checkpoint used by every run above. Full list:
`r2/logs/model_hashes.txt`.

| file | bytes | sha256 |
|---|---|---|
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign/model.safetensors` | 3,833,402,552 | `391e8db219f292c515297cdceeb43e4eae67cdde35fa57e79a6a8a532fca0522` |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign/speech_tokenizer/model.safetensors` | 682,293,092 | `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` |
| `Qwen3-TTS-12Hz-1.7B-VoiceDesign/vocab.json` | 2,776,833 | `ca10d7e9fb3ed18575dd1e277a2579c16d108e32f27439684afa0e10b1440910` |
| `Qwen3-TTS-Tokenizer-12Hz/model.safetensors` | 682,293,092 | `836b7b357f5ea43e889936a3709af68dfe3751881acefe4ecf0dbd30ba571258` |

All checkpoint files carry mtimes of 2026-12-13 09:36–10:02 — nothing was rewritten after
sealing, and the tokenizer weights are byte-identical between the VoiceDesign and Tokenizer
snapshots, as expected.

## 5. Candidates examined and ruled out (with evidence)

| Candidate | Verdict | Evidence |
|---|---|---|
| Harness / QTT code changed | **ruled out** | `git diff 8b53e17 5df2271 -- research/QTT-GRAPH-1.0/qtt research/QTT-GRAPH-1.0/scripts` is **empty**; the sealing branch and the RGP branch have byte-identical harness code |
| Model snapshot changed | **ruled out** | checkpoint files unmodified since 2026-12-13 10:02; `generation_config.json` byte-identical to the documented reference sampling |
| Sampling parameters changed | **ruled out** | §3, read from the live `generation_config` at run time |
| PyTorch / ROCm / transformers / qwen_tts version change | **ruled out** | 2.12.0+rocm7.14.1 / 4.57.3 / 0.1.1 unchanged; `site-packages` torch + transformers mtimes 2026-12-13; only the matplotlib family was added 2026-12-14 09:02 (no numerics path) |
| GPU driver changed | **ruled out** | 32.0.32029.2010, driver date 2026-11-18; nothing written to DriverStore on 12-13/12-14 |
| Windows update caused it | **ruled out** | KB5137299 + KB5143579 installed **14:16:16**, i.e. *after* the drift was already observed at ~12:42 and after the 14:13 reboot began |
| Compute units / VRAM degraded by TDR | **ruled out** | live `multi_processor_count` = **48**, `total_memory` = 23.98 GiB — both equal the sealed `MISSION_STATE.json` fingerprint |
| MIOpen user DB / cache state | **ruled out** | D1, D4 |
| hipRTC include shims from another project | **ruled out** | D2 (and the variable was written 2026-11-16, before sealing) |
| TDR as root cause | **NOT ESTABLISHED** | see §6 |
| MIOpen solver selection as root cause | **NOT ESTABLISHED** | D1/D3/D4 give no mechanism |

## 6. What is and is not established about the trigger window

Established by timestamp evidence:

- The sealed environment was verified bit-exact **today at 09:05**
  (`research/QTT-GRAPH-1.1-S/MISSION_STATE.json`, "updated 2026-12-14T09:05",
  60/60 bit-exact).
- The first observed drift is the real-model RGP session around **12:42**, which
  is also when the AMD Bug Report Tool reported a driver timeout.
- The drift survives a normal Windows restart (this report).

Not established:

- **That the driver timeout is the cause.** No `Display`/`amdkmdap` TDR event
  (ids 4101/4102) exists in the System event log for the last 7 days. The 12:42
  event is documented in the prior session only through the AMD Bug Report Tool
  dialog (`screenshots/bugtool_state.png`). TDR remains a *coincident*
  observation, not a demonstrated mechanism.
- **That MIOpen is the cause.** Nothing in D1–D4 moves the output.

## 7. Why a restart plausibly did not clear it

A Windows "restart" performs a warm reset: it does not remove power from the
PCIe device, and with fast startup the GPU is not re-initialised from scratch.
A driver/graphics state left behind by a device timeout can therefore survive a
restart. This is consistent with what is observed, and it is testable — but it
requires a **system-level action that this session must not take unilaterally**
(see §8).

## 8. Recommended next actions (require the operator)

Ordered by cost, each a distinct hypothesis test:

1. **Full cold power cycle** — shut down, switch the PSU off / unplug for ~30 s,
   power on. This is the only step that re-initialises the GPU device state that
   a warm restart preserves. (Not performed here: forbidden without approval.)
2. If the reference returns after (1), re-run
   `scripts/r2_reference_check.py` for B1/F1/F2/F4 ×2 before any capture.
3. If it does not return, capture a **bit-level numerics diff** against a sealed
   reference tensor (a small deterministic probe), to localise whether the
   deviation is in MIOpen GEMM, SDPA, or the vocoder — this is the bounded
   diagnostic that would replace further speculation.
4. Only then consider a driver clean reinstall — explicitly out of bounds without
   approval.

## 9. Consequence for the mission

- R2-01 = **REFERENCE_NOT_RECOVERED**.
- R2-04 (real F4 GPU timeline) = **BLOCKED** by the mission's own gate
  ("only after the reference environment is recovered").
- R2-05 (formal F1/F4 hardware comparison) = **BLOCKED** for the same reason.
- R2-03 (model-independent large-graph reproducer) proceeds — it does not depend
  on the model environment. See `LARGE_GRAPH_CAPTURE_ROOT_CAUSE_REPORT.md`.
- The sealed **2.9536×** result is untouched and is not re-litigated here.

## 10. Note on a pre-existing claim that this run corrects

Earlier documents state that clearing the MIOpen 3.5.2 persistent cache "did not
restore the reference" and infer that MIOpen find-mode solver selection is the
mechanism. D1/D3/D4 now show the *opposite* direction of evidence: restoring the
backed-up user DB changes nothing, disabling the cache changes nothing, and
immediate (benchmarking) find cannot even run. The MIOpen hypothesis should be
downgraded to "not supported by evidence" in the RGP pack (see R2-02).