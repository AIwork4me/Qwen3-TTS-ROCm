# R3-01 — Current Reference Scientific Qualification

**Reference ID:** `QTT-REFERENCE-CURRENT-R3-V1` · **Experiment:** `QTT-GRAPH-1.2-R3`
**Manifest:** `reference/CURRENT_REFERENCE_MANIFEST.json` · **Frame table:** `reference/FRAME_LEVEL_COMPARISON.csv` ·
**Machine verdict:** `reference/REFERENCE_EQUIVALENCE.json`

---

## 1. Frozen workload

| Item | Value |
|---|---|
| Model | Qwen3-TTS-12Hz-1.7B-VoiceDesign (local snapshot; 37 files, 9,746,696,384 B, aggregate SHA256 in the environment fingerprint) |
| Scenario | `vd_short` → text key `casting_short_vd` (F01 pronunciation dictionary applied) |
| Voice description | `voice_description_v4_0` |
| Seed | 101 (`torch.manual_seed(101)` immediately before the timed region) |
| dtype / attention | bfloat16 / official SDPA with the MATH backend (fused flash + mem-efficient disabled by the platform probe) |
| Sampling (read live) | `do_sample=true, temperature=0.9, top_p=1.0, top_k=50, repetition_penalty=1.05, num_beams=1; subtalker_dosample=true, subtalker_temperature=0.9, subtalker_top_p=1.0, subtalker_top_k=50` |
| Max generation length | official checkpoint default (2048 new tokens for the talker path; `max_length=8192`) |
| Graph configuration | `GraphRuntime(step_attention='auto'→'official', buckets=(256,512,1024,2048,4096,8192), initial_frames=160)`

| Hardware / software | RX 7900 XTX (gfx1100, 48 CU), driver 32.0.32029.2010, HIP 7.14.60850, PyTorch 2.12.0+rocm7.14.1, transformers 4.57.3, MIOpen 3.5.2 |

## 2. Protocol

13 independent **cold processes** (one generation each, one backend each), executed sequentially with no other
GPU consumer, no profiler attached:

* B1 (`official`) × 4 processes, F1 (`static_eager`) × 3, F2 (`pred_graph`) × 3, F4 (`full_graph`) × 3.
* Each process: load model → install runtime (graph backends) → one frozen generation → dump codes `.npy` + record.
* Instrumentation per generation: the existing `speech_tokenizer.decode` observer only (keeps a reference to the codes tensor).

## 3. Results

| mode | tag | pid | frames | EOS in codes | codes SHA256 (16) | pcm SHA256 (16) | wall s | ms/frame |
|---|---|---|---|---|---|---|---|---|
| F4 | r1 | 11880 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 19.07 | 84.02 |
| F4 | r2 | 2768 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 18.62 | 82.02 |
| F4 | r3 | 12220 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 18.48 | 81.41 |
| B1 | o1 | 6956 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 32.42 | 142.83 |
| B1 | r1 | 18948 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 33.40 | 147.11 |
| B1 | r2 | 13980 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 33.84 | 149.05 |
| B1 | r3 | 2724 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 32.92 | 145.00 |
| F2 | r1 | 10016 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 22.07 | 97.24 |
| F2 | r2 | 1880 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 20.56 | 90.56 |
| F2 | r3 | 4772 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 20.61 | 90.80 |
| F1 | r1 | 5180 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 29.70 | 130.86 |
| F1 | r2 | 8636 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 29.34 | 129.23 |
| F1 | r3 | 7452 | 227 | 0 | `7de7a0ea73da5dc7` | `1327c65c55eefdd5` | 29.24 | 128.82 |

**Frame-level comparison:** `FRAME_LEVEL_COMPARISON.csv` has one row per frame (227) with the reference
frame hash and, for every run, the frame's `cb0` and a bit-equality flag. First divergence index vs
`official/r1`: **none in any run** (all 227 frames equal in all 13 runs).

## 4. Verdicts

| Check | Verdict |
|---|---|
| Same frame count in every run | **PASS** (227) |
| Same tensor shape / dtype | **PASS** (227 × 16, int64) |
| Same codes SHA256 | **PASS** (1 distinct hash over 13 runs, 4 backends) |
| Same PCM SHA256 | **PASS** (1 distinct hash over 13 runs) |
| Per-frame equality | **PASS** (227/227 frames identical in every run) |
| EOS token present in the codes tensor | **NO** — 2150 does not appear in any of the 16 codebook columns of any run |
| Stop caused by max generation length | **NO** — `frames = 227 ≪ max_new_tokens-1 = 2047`; `frames_eq_cap_minus_1` is false in every run |
| Current reference stable across independent processes | **PASS** |
| B1/F1/F2/F4 compute the same output | **PASS** |
| Instrumentation does not change the trajectory | **PASS** — the RGP-captured F4 run (R3-03) reproduced codes `7de7a0ea…4690f`, 227 frames, no EOS |

### 4.1 What stopped the generation — **answered**

`scripts/r3_stop_probe.py` wraps the talker's `generate()` and records the raw token stream. Result, identical in
all four backends (`reference/runs/stop_*_s1.json`):

| backend | talker tokens | last token | EOS positions | codec frames | wall |
|---|---|---|---|---|---|
| B1 | **228** | **2150 (EOS)** | [227] | 227 | 32.51 s |
| F1 | **228** | **2150 (EOS)** | [227] | 227 | 28.51 s |
| F2 | **228** | **2150 (EOS)** | [227] | 227 | 21.30 s |
| F4 | **228** | **2150 (EOS)** | [227] | 227 | 18.97 s |

The model generated **228 talker tokens and stopped on EOS**; the speech tokenizer emits the 227 valid
codec frames and drops the EOS token, which is why `codes` never contains 2150. Therefore:

* the 227-frame trajectory is a **naturally terminated generation**, not a length truncation and not a
  missed EOS;
* the earlier wording "227 frames, no EOS" described the *codes tensor*, not the stop reason, and is
  corrected here;
* the historical 217-frame reference was also a natural EOS termination — the difference between the two
  is a **different sampling trajectory**, not a different stop condition.

## 5. Historical reference — explicitly isolated

| | Historical | Current |
|---|---|---|
| Frames | 217 | 227 |
| Codes SHA256 | `6fdf78311d57e67a…5f99d` | `7de7a0ea73da5dc7…4690f` |
| PCM SHA256 | `6c18ca46a05a1cf6…1a469f` | `1327c65c55eefdd5` |
| Status | **NOT RECOVERED**, frozen, untouched | reproduced 13/13 |

The historical reference is **not deleted, not overwritten, not redefined** and is **not** a gate for this
mission. The current reference is qualified **for hardware performance research only**; it does not inherit the
historical product-quality qualification, and nothing in this pack claims that it does.

## 6. Consequences for the rest of the mission

* Every performance experiment in R3-04/R3-06 is required to reproduce codes
  `7de7a0ea73da5dc7…4690f`; any run that does not is rejected (the benchmark harness records the hash per
  generation and the tests assert it).
* The captured RGP profile in R3-03 is only admissible because its target reproduced the same hash.
* The cold-process wall times of this section are reported separately from the warm steady-state benchmark of
  R3-04; the two must never be mixed in one table.