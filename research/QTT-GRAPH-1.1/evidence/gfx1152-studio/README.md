# Radeon 860M · Windows 11 · Studio GPU checks

**Follow-up** · The [predictor-only evaluation](../gfx1152-f2/README.md) keeps the official outer generation loop. A [separate F4 overlay](../gfx1152-f4/README.md) changes the attention layout and projections. The full-graph findings below apply to the unmodified 1.1.0 graph.

2026-12-14 · gfx1152 · driver 32.0.22032.14003 · Python 3.12.13 · ROCm 10.2.0 · torch 2.14.0+rocm10.2.0 · HIP 7.17.26434 · transformers 4.57.3 · qwen-tts 0.1.1.

**Keep the official BF16 / SDPA GPU backend on this stack.** The [1.1.0 selector](https://github.com/AIwork4me/Qwen3-TTS-ROCm/tree/72308a7df23c473a330c1d74983645b285367f77/runtime) chose `official`. The [fingerprint](device.json) differs from the qualified environment in gfx, torch and HIP. This is a bounded compatibility check. It does not qualify a platform, change the selector, estimate a speedup or certify perceived quality.

## Evidence

- The [device checks](device.json) passed BF16 matmul, SDPA and both long and binary mask position checks. No gfx1151 RoPE workaround was applied.
- The unmodified [SDPA diagnostic](../../../QTT-GRAPH-1.0/scripts/diag_sdpa.py) ran each backend in its own process. [Results](sdpa_eager_diag.json) show 45/45 executable cases for auto and math, 0/45 for forced flash and 0/45 for forced memory-efficient attention with default settings. Rounded sums agree for auto and math. This diagnostic alone cannot establish bitwise equality.
- In the [first VoiceDesign comparison](design.json), seed 101 produced 28 codec frames and 53,760 samples through the official API. A research-only F4 invocation replayed 27 times without fallback and produced 27 frames and 51,840 samples. The code and float32 PCM hashes both changed. The probe stopped at the first failed check. First-call initialization and different output lengths confound raw times.
- A [second process](design-repeat.json) ran the official call twice before F4. Both official calls reproduced the original official hashes. The graph reproduced the earlier graph hashes and the same one-frame difference. This establishes a repeatable discrepancy for this fixture. Its cause and perceptual impact remain open.
- In the [Base ICL comparison](base.json), two official calls produced the same 25 generated frames and the same 48,000-sample PCM at seed 101. F4 replayed 26 times and returned 26 frames and 49,920 samples. Both hashes differed from the matched official control. The original reference came from the independent short prompt above, outside the Studio casting workflow.

## Studio audition run

The [Studio worker](https://github.com/AIwork4me/VoiceDesignStudio/blob/f5a9eb6462ef9314bcd40492bfd5555c934008b9/studio/engine.py) generated three sequential F01 readings on the official GPU path in a single process. The first model load took 7.62 s. Each [row](studio.json) times the synchronized generation call, excluding model loading, output checks, disk writes and loudness matching. RTF is generation time divided by waveform duration. These are observations for three different samples, not independent repeated timings for one fixed output.

| Candidate | Audio (s) | Generation (s) | RTF | EOS |
| --- | ---: | ---: | ---: | --- |
| A | 14.48 | 129.83 | 8.97 | yes |
| B | 16.32 | 130.94 | 8.02 | yes |
| C | 15.60 | 123.23 | 7.90 | yes |

Reproduce with `VDS_QTT=auto`, the built-in F01 description, dictionary, text and default sampling, three candidates and starting seed 3185854025. All originals were finite mono 24 kHz audio with zero samples at or above the Studio clipping threshold. Each playback copy retained the original sample count and measured −18.0 LUFS with FFmpeg ebur128. Listening decisions remain with the user. The evidence excludes recordings, workspace identifiers and machine-local logs.

## Reproduction

Use a fresh process per command with the [Studio pins](https://github.com/AIwork4me/VoiceDesignStudio/tree/f5a9eb6462ef9314bcd40492bfd5555c934008b9/requirements) for gfx1152 and the two Studio snapshots under `VDS_MODELS/<revision>/`. Set `PYTHONPATH` to the pinned runtime directory containing `qtt_runtime`. Run from the repository root in PowerShell. Use a fresh local output directory to keep generated WAVs and machine paths out of Git.

```powershell
$out = Join-Path $env:TEMP ("qtt-" + [guid]::NewGuid())
$probe = "research/QTT-GRAPH-1.1/scripts/probe_studio.py"
python -m qtt_runtime.selftest
python $probe --device-only --out "$out/device.json"
New-Item -ItemType Directory -Path "$out/scripts" | Out-Null
Copy-Item research/QTT-GRAPH-1.0/scripts/diag_sdpa.py "$out/scripts/"
python "$out/scripts/diag_sdpa.py"
python $probe --kind VoiceDesign --out "$out/design.json" --graph-trial
python $probe --kind Base --out "$out/base.json" --repeat-official --graph-trial
python $probe --kind VoiceDesign --out "$out/control/design-repeat.json" --repeat-official --graph-trial
```

The [probe](../../scripts/probe_studio.py) saves its JSON before returning a nonzero exit on a mismatch. Run the commands individually and inspect each verdict. Base uses the first **official** synthetic reference WAV and its text for ICL. Only the generated suffix contributes to the Base codec hash. Offline generation uses the checkpoint sampling defaults, a 256-token cap and a single utterance per call. Timings bracket the public generation API with GPU synchronization and include the code observer, waveform decoding and any graph capture. Loading, reference embedding and file I/O are excluded.
