# Radeon 860M · predictor-only replay in Voice Design Studio

**Follow-up** · The [checked F4 experiments](../gfx1152-f4/README.md) isolate the static attention divergence and test a separate, locally compiled HIP kernel. The measurements here describe the original F2 profile.

2026-12-14 · Windows 11 · gfx1152 · driver 32.0.22032.14003 · Python 3.12.13 · ROCm 10.2.0 · torch 2.14.0+rocm10.2.0 · HIP 7.17.26434 · transformers 4.57.3 · qwen-tts 0.1.1. See the [original device checks](../gfx1152-studio/device.json).

The [optional 860M extension](../../../../runtime/qtt_runtime/gfx1152.py) reuses the [pinned 1.1.0 predictor graph](https://github.com/AIwork4me/Qwen3-TTS-ROCm/blob/72308a7df23c473a330c1d74983645b285367f77/runtime/qtt_runtime/core.py) for the 15 sub-codebooks per frame. The official outer loop, dynamic KV cache, BF16, SDPA, sampling settings and speech decoder remain in place. This is a narrow opt-in for the two pinned 1.7B snapshots, one sample at a time, in a serial Studio worker. The global platform list and the full-graph selector are unchanged.

## Why only the predictor

[The earlier full graph test](../gfx1152-studio/README.md) changed the output on both models. In a [decoder-input comparison](ablation.json), seed 101 diverged at zero-based frame 21, codebook 12 for both the full graph and the static eager implementation. Each produced the same 27 frames versus 28 in official generation. Replay is unnecessary to reproduce this difference. The experiment does not isolate a single underlying kernel or operation. Predictor-only replay preserved every code and the final GPU RNG state at seeds 101 and 991. Full-graph and static eager execution remain excluded from this extension.

## Matched measurements with the guard enabled

| Fixture | Output | Official (s) | F2 (s) | Time saved |
| --- | ---: | ---: | ---: | ---: |
| [VoiceDesign](design.json) | 2.24 s | 9.64 | 8.27 | 14.2% |
| [Base ICL](base.json) | 2.00 s | 8.54 | 7.54 | 11.7% |
| [F01 A](f01.json) | 14.48 s | 65.88 | 56.14 | 14.8% |

These are individual warm comparisons, with the same text, sampling parameters, seed and model instance in each pair. Every measured accelerated call matched the official codec tensor, float32 mono PCM at 24 kHz and final GPU RNG state by SHA-256. All had one first-frame check, one replay per generated frame and zero fallbacks. The Base comparison excludes the reference prefix. The [synthetic probe](../../scripts/probe_studio.py) supplies its own reference and transcript.

- Short samples use seed 101. Compare the second official call to the final F2 call. Each short run also includes a seed 991 pair, a capture call and a final official control. See the raw rows for run order and timing variation.
- The 14.48 s F01 A sample uses seed 3185854025. Its first accelerated call took 82.96 s including initialization and capture. The table pairs the subsequent official and accelerated calls. The second accelerated call creates a fresh graph in the warmed process. This pair saved 9.73 s. All three waveforms match the [earlier Studio original](casting-control.json) across 347,520 samples.
- Synchronized wall time covers the public generation call through waveform decoding, including the code observer and graph setup when applicable. Model loading, ICL reference setup, disk writes and loudness matching are outside the timed region. Kernel tuning on new lengths, system load and call order can affect times. These observations cannot establish a typical end-to-end speedup, universal bit equality or listening quality.

## Integration and failure handling

The [Studio worker](https://github.com/AIwork4me/VoiceDesignStudio/tree/b10e330cf1c19ba22b71d830459618ffa642badd) loads the extension only in auto mode. The extension checks the runtime and core source, model revision, layout, attention, precision and predictor arguments. A different platform or unsupported sampling request uses the official path. Each utterance compares its first predictor output and CPU/GPU random states against the official predictor at the same offset. Subsequent frames use the fixed-shape graph without repeating the reference computation. This check cannot detect every possible later divergence.

- [VoiceDesign](engine-design.json) and [Base ICL](engine-base.json) read the saved WAV back and compare it to the paired official sample. For VoiceDesign, a second call flips a predictor code and advances both random streams on purpose. The worker discards that attempt, restores both states and regenerates the utterance through official generation. The next call stays on the official path. Both saved files matched the official PCM and GPU random state. The CPU random state also matched the normal run.
- [F01 B and C](casting.json) run consecutively in one isolated worker. Both outputs match the [prior official recordings](casting-control.json) sample for sample. This check uses the built-in F01 fixture and seeds 3185854026 and 3185854027. Across A, B and C, all 1,113,600 samples (46.40 s) matched. The user workspace, listening notes and approval state are outside the test.
- [CPU guard tests](../../scripts/check_860m_guard.py) exercise code drift, RNG-only drift, skipped replays, unsupported parameters, platform and source changes, and propagation of device errors.

## Why the 7900 XTX result differs

The [1.1-S formal result](../../../QTT-GRAPH-1.1-S/FINAL_REPORT.md) is 2.9536× on the RX 7900 XTX (gfx1100, torch 2.12, HIP 7.14) with a **fused F4** graph. It combines two VoiceDesign scenarios using the geometric mean of their paired median speedups. The [predictor-only ablation](../../../QTT-GRAPH-1.1-S/ABLATION_REPORT.md) on that platform reached 2.19–2.21×. The 860M Studio F01 A result above is a **single guarded F2 pair** on gfx1152 with torch 2.14 and HIP 7.17. The ratio is 1.173×, or 14.8% less time.

To check the remaining gap, the [prefix probe](../../scripts/measure_860m_prefix.py) used the original 1.1-S `vd_short` prompt, pronunciation rules, instructions and seed 101 with the Studio snapshot. It measured the first 24 frames through the decoder input in a separate process. Each backend had a five-frame warmup. Order was B1, F2, F4, F4, F2, B1. These are arithmetic means of [two observations per path](prefix.json) in milliseconds per frame.

| 860M path | Wall time | Predictor host call | Predictor stream interval | Codes vs B1 |
| --- | ---: | ---: | ---: | --- |
| B1 official | 382.6 | 215.6 | 213.3 | reference |
| F2 predictor only | 305.4 | 9.2 | 134.4 | identical |
| F4 full graph, research only | 301.2 | inside graph | inside graph | both differ at frame 2, codebook 2 (one-based) |

All four graph calls recorded 24 replays and zero fallbacks. F2 removes most host time inside the predictor call, but the stream still spends 134.4 ms per frame between events, and the rest of the pipeline remains substantial. Host and stream intervals overlap. Host time includes waits and stream events can include idle time. The [mechanism report](../../../QTT-GRAPH-1.1-S/STATISTICAL_AND_MECHANISM_REPORT.md) explains why removing individual kernel submissions leaves the GPU work in place. This probe cannot separate memory bandwidth, compute, driver and library costs.

The raw F2 prefix ratio was 1.25× **without** the Studio guard, audio decoding or file handling. F4 showed similar wall time but failed parity. The prefix includes prefill, uses event instrumentation and stops before waveform generation. It is a diagnostic, not a replacement for the full-utterance or five-process measurements. No production settings changed.

## Reproduction

From this repository root, use the [Studio environment and installation instructions](https://github.com/AIwork4me/VoiceDesignStudio/blob/b10e330cf1c19ba22b71d830459618ffa642badd/docs/amd-runtime.md) with the two snapshots in `VDS_MODELS/<revision>`. Use the Studio Python environment for `python` and set `PYTHONPATH` to the directory containing the pinned `qtt_runtime` package plus the 860M extension. The script below adds the sibling Studio checkout. Keep all local logs and recordings outside Git. Run each command in its own Python process.

```powershell
$env:PYTHONPATH = "$env:PYTHONPATH;$(Resolve-Path ..\VoiceDesignStudio)"
$env:HF_HUB_OFFLINE = "1"
$out = Join-Path $env:TEMP ("f2-" + [guid]::NewGuid())
$s = "research/QTT-GRAPH-1.1/scripts"
$ref = "$out/probe-reference.wav"
python "$s/check_860m_guard.py" -v
python "$s/probe_studio.py" --kind VoiceDesign --out "$out/reference.json"
python "$s/bench_860m_f2.py" ablation --out "$out/ablation.json"
python "$s/measure_860m_prefix.py" --out "$out/prefix.json"
python "$s/bench_860m_f2.py" design --out "$out/design.json"
python "$s/bench_860m_f2.py" base --reference $ref --out "$out/base.json"
python "$s/bench_860m_f2.py" f01 --out "$out/f01.json"
python "$s/check_860m_studio.py" design --control "$out/design.json" --out "$out/engine-design.json"
python "$s/check_860m_studio.py" base --reference $ref --control "$out/base.json" --out "$out/engine-base.json"
python "$s/check_860m_studio.py" casting --control "$s/../evidence/gfx1152-f2/casting-control.json" --out "$out/casting.json"
```

The benchmark stops on mismatch or missing replay. The ablation is a research-only diagnostic that intentionally records divergent results. The Studio checks use temporary workspaces and delete their own generated recordings on exit. To restore official generation, set `VDS_QTT=off` and restart the local service.
