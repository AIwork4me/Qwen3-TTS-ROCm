# Environment — RGP Profiling Sessions (QTT-GRAPH-1.1-RGP)

All values re-verified on 2026-12-14 before any capture. **No driver, ROCm runtime,
or PyTorch change was made** — the platform is exactly the sealed QTT-GRAPH-1.1-S
fingerprint platform.

## Hardware / OS

| Item | Value |
|---|---|
| GPU | AMD Radeon RX 7900 XTX (gfx1100 / Family 91, Device 744C rev C8, PCI 3:0:0) |
| GPU memory | 23.98 GiB GDDR6, 960 GB/s, 384-bit |
| GPU clocks | shader 500–2304 MHz, memory 96–1250 MHz (100 MHz GPU timestamp) |
| CPU | 13th Gen Intel Core i7-13700K (16C/24T, 3.40 GHz) |
| RAM | 31.8 GB DDR5 + 55.8 GB swap |
| OS | Windows 11 Pro (build 26100) |
| Display adapters present | RX 7900 XTX + Intel UHD 770 + virtual display adapters |

## Software (verified unchanged)

| Item | Value |
|---|---|
| GPU driver | 32.0.32029.2010 (Adrenalin packaging 26.20.29.02-261116a-206168C, 26.11.2, 2026-11-16) — the sealed research driver |
| PyTorch | 2.12.0+rocm7.14.1 (`C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/.venv`, Python 3.12.16) |
| HIP runtime | 7.14.60850 |
| MIOpen | 3.5.2 (torch `backends.cudnn.version()` = 3005002) |
| Profiling tools | Radeon Developer Tool Suite 2026-10-02-1872 (RGP v2.7.1.13), unpacked from official GPUOpen zip, SHA256 `128fdebb…3917e` |
| Models | sealed local `models/` (`QWEN3_TTS_ROCM_MODELS_DIR`), snapshot `1fb7c3d2a45e5da3` |

## Attention platform (per-record probe, identical to frozen reference)

```
{"hip": "7.14.60850", "fused_disabled": true, "flash_enabled": false,
 "mem_efficient_enabled": false, "math_enabled": true}
```

## Workload (all RGP02 sessions)

- Scenario `vd_short` — text `casting_short_vd`, voice description F01 V4.0,
  seed **101**, BF16, checkpoint-default sampling (do_sample, temperature 0.9,
  top_k 50, top_p 1.0, repetition_penalty 1.05), natural EOS.
- One cold process per (backend, capture) session; backend installed via
  `qtt.GraphRuntime` exactly as in QTT-GRAPH-1.1-S (`official`, `static_eager`,
  `pred_graph`, `full_graph`).
- Bit-exactness gate: codes SHA256 `6fdf7831…5f99d`, PCM SHA256 `6c18ca46…1a469f`,
  217 frames, 24 kHz (frozen in `audio/representative_pair_manifest.json` of PR #7).

## Deviations / incidents during this mission

1. **2026-12-14 ~12:42 — GPU driver timeout (TDR)** during the first dev-driver-attached
   real-model generation (AMD Bug Report Tool: "驱动程序超时"). Windows reset the driver.
   No driver version change; the adapter recovered.
2. **Post-TDR drift**: after the TDR, fresh processes generate a *different, self-consistent*
   vd_short/seed-101 result (227 frames, no EOS, codes sha256 `7de7a0ea73da…`) instead of
   the frozen 217-frame/EOS reference — while the raw GPU numerics probe is healthy
   (fp32 GEMM max rel err 8e-7 vs fp64 CPU), model files unchanged (no writes since
   2026-12-13), and clearing the MIOpen 3.5.2 persistent cache did NOT restore the
   reference (backup: `miopen352_backup_*/`). Deterministic within and across processes;
   CLI-attached and clean no-CLI runs drift identically. Consequence: captures from this
   window are labeled STRUCTURE-ONLY.

   **R2 correction (2026-12-14, after the normal restart).** The earlier working
   hypothesis — "post-TDR GPU power/measurement state shifts MIOpen find-mode solver
   selection" — is **withdrawn: it is not supported by any measured evidence.** See
   `REFERENCE_RECOVERY_REPORT.md`. Bounded diagnostics after the restart show:
   restoring the backed-up MIOpen user DB changes nothing; `MIOPEN_DISABLE_CACHE=1`
   changes nothing; removing `HIPRTC_COMPILE_OPTIONS_APPEND` changes nothing; and
   `MIOPEN_FIND_MODE=IMMEDIATE` cannot even run (`miopenStatusUnknownError`), so solvers
   are not being re-benchmarked at run time on this box. The drift also **survives a
   normal Windows restart** (11 runs, 1 distinct codes hash, 227 frames, no EOS). The
   trigger is therefore not established. TDR remains a coincidence in time, not a
   demonstrated mechanism.
3. **Warmup crashes under dev-driver attach**: 3 of 8 real-model sessions crashed at the
   first voice-encoder forward (`torch_cpu!at::_ops::conv_transpose1d…`, unhandled
   exception / ucrt terminate) — flaky, not backend-specific (F1-run1, F4-c01, F4-c07
   crashed; F1-run2, F4-c02/c03/c08, B1-c01, F2-c01 survived). Retried sessions document
   each outcome.
4. No admin elevation was used anywhere in this mission.

## R2 environment re-verification (2026-12-14, after the normal restart)

| Item | Value after restart |
|---|---|
| Boot | 2026-12-14 **14:13:34** (clean shutdown 14:13:04, Kernel-General id 13) |
| GPU driver | 32.0.32029.2010 — unchanged, not reinstalled |
| TdrDelay / TdrDdiDelay / TdrLevel | **not set** (defaults; nothing was disabled) |
| Display driver timeout events (4101/4102) in System log, last 7 days | **none** — the 12:42 timeout is documented only through the AMD Bug Report Tool dialog, not a Windows watchdog event |
| PyTorch / HIP / MIOpen / transformers / qwen_tts | 2.12.0+rocm7.14.1 / 7.14.60850 / 3.5.2 / 4.57.3 / 0.1.1 — unchanged |
| Compute units / VRAM | 48 / 23.98 GiB — identical to the sealed `MISSION_STATE.json` fingerprint |
| Windows updates | KB5137299 (.NET) and KB5143579 (2026-12 cumulative) installed **14:16:16**, i.e. *after* the drift began and after this restart started — not the cause |
| MIOpen user DB | `%USERPROFILE%\.cache\miopen` absent (was cleared at 12:52); backup kept in `research/QTT-GRAPH-1.1-RGP/miopen352_backup_125230/` |
| User env var | `HIPRTC_COMPILE_OPTIONS_APPEND` = third-party MIOpen header shims, written **2026-11-16** (predates sealing; A/B tested, no effect) |

No validation run had the RDP CLI, RDS, or an RGP GUI attached.