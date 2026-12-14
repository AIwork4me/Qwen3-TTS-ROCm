# Radeon 860M · checked F4 v2

**Follow-up** · [Multi-text, multi-seed validation on the same 860M](../../strict-860m/README.md) found 58/60 bit-identical formal pairs. Only 7/18 isolated same-length repeat pairs both matched and reached 3×. The two-pair observation below is specific to its original fixture.

**2026-12-14 · Two warm pairs on the same 14.48 s F01 A waveform reached 3.207× and 3.146×.** The geometric mean is **3.1765×**. All six calls matched the stored official code and PCM hashes and final GPU RNG. Their CPU RNG states were also identical. The first v2 call including backend setup took 41.69 s. The 3× result applies to this warm example. It is not a first-job, all-text or all-voice guarantee.

Windows 11 · Ryzen AI 7 PRO 350 · Radeon 860M (gfx1152) · torch 2.14.0+rocm10.2.0 · HIP 7.17.26434 · ROCm 10.2.0 · Transformers 4.57.3 · qwen-tts 0.1.1. Use the same model revisions and [device](../gfx1152-studio/device.json) as the [checked F4 v1 study](../gfx1152-f4/README.md). The optional overlay uses locally compiled HIP kernels and the MIOpen immediate API. The [7900 XTX evaluation](../../../QTT-GRAPH-1.1-S/FINAL_REPORT.md) used a different stack, PyTorch-only implementation and 60 paired samples.

## Matched measurements

The [schedule and raw observations](compare.json) use seed 3185854025 and the unmodified Studio F01 example. Both paths run on one loaded model. The [harness](../../scripts/compare_860m_v2.py) removes the graph and disables immediate convolution for official calls. The first two calls are kept separate from the pairs. Pair order reverses for the second pair.

| Call or pair | Official (s) | v2 (s) | Official / v2 |
| --- | ---: | ---: | ---: |
| First use of each path, v2 first | 85.61 | 39.86 + 1.83 setup | shared process |
| Warm, official first | 72.83 | 22.71 | 3.207× |
| Warm, v2 first | 72.79 | 23.13 | 3.146× |
| Arithmetic mean time | 72.81 | 22.92 | 68.5% less time |

Synchronized wall time covers generation, a codec observer and final waveform decode. The check runs on the first frame of each accelerated call. Each accelerated call had 181 replays, eight immediate convolution calls and zero retries. Every output had 347,520 samples at 24 kHz. The earlier [v1 measurement](../gfx1152-f4/checked-f01.json) took 27.26 s warm with a 68.88 s official control. Times differ between sessions, so use paired ratios within the same run. These two pairs on one seed are too limited to estimate a general speedup.

Model loading, disk writes and loudness matching are excluded. The first v2 backend setup includes kernel preparation. Preparing the MIOpen handle took 14.86 s on a helper thread, overlapping generation. Adding that duration to the wall clock would double count it. The first official call reused the process, but still did its own convolution searches. In the paired trial both paths had already synthesized the same length. Warm decoder time was 0.66–1.05 s. The large steady-state gain comes from generation.

## Double-vector predictor pass

The first predictor input has two rows. Its five transformer layers and head make 36 unbiased projections. The [two-row benchmark](pairs.json) measured 7.71 ms per frame after weighting each shape by its call count. Splitting the rows into two v1 GEMV calls took an estimated 5.33 ms, but changed **263 of 380,928 BF16 outputs**. We also tested five FP32 accumulation patterns on a second fixture. Sequential, even/odd, paired eight-element sums, consecutive eight-element sums and pairwise 16-element trees produced 271, 281, 277, 266 and 281 differences respectively. **All six alternatives were rejected.** The shipped graph retains the stock two-vector projections, biased input projection, original weights, prefill and sampling.

## Small operations inside the graph

The [capture-only implementation](../../../../runtime/qtt_runtime/fused_860m.py) temporarily replaces the following operations while building a single worker's graph. The context restores all methods on exit. [Synthetic timings](operations.json) are mean microseconds per call inside graphs with 12 timed replays. The baseline uses v1 grouped attention. All twelve sampled shapes produced equal BF16 outputs.

| Operation | Prior (µs) | Fused (µs) |
| --- | ---: | ---: |
| RMSNorm, 16 × 128 | 28.07 | 6.69 |
| RMSNorm, 1 × 1024 | 24.53 | 7.54 |
| RMSNorm, 1 × 2048 | 18.88 | 8.85 |
| Predictor RoPE | 44.82 | 5.97 |
| Talker interleaved RoPE | 61.66 | 5.83 |
| Attention, 269 valid of 512 | 391.53 | 291.16 |
| Attention, 191 valid of 255 | 293.23 | 299.70 |

RMSNorm keeps the observed four-element FP32 input groups, shared-memory reductions and increasing ROCm shuffle offsets. Computing the reciprocal square root at double precision and converting back to FP32 preserves the observed reference rounding. The two RoPE products round to BF16 separately before addition. The packing kernel scales keys in their original order and gathers values with the existing length-dependent permutation. It leaves the score product, softmax and value product to PyTorch. Small isolated differences, including the slight regression at capacity 255, can vary with clocks and memory pressure.

## Cold waveform decoding

The [isolated stock run](stock.json) decoded stored F01 A codes in 22.88 s on first use and 0.66 s on reuse. Switching the whole process to [FAST](fast.json) reduced initialization work but **all five PCM hashes differed**. This override is excluded from Studio.

[Stock layer hashes](stock-layers.json) and [FAST layer hashes](fast-layers.json) cover 37 convolution calls. They first differ at zero-based layer 11 with identical inputs. [Eight algorithm choices changed](solver-diff.json), all in the 7-tap convolutions at dilation 3 or 9. The stock dynamic search selected implicit GEMM, solution 137 (`ConvHipImplicitGemmGroupFwdXdlops`). On this stack the competing GEMM needed more workspace than was available for these eight operations. FAST selected a different algorithm. For background see AMD's [find modes](https://rocm.docs.amd.com/projects/MIOpen/en/docs-6.4.2/how-to/find-and-immediate.html) and [immediate convolution API](https://rocm.docs.amd.com/projects/MIOpen/en/latest/doxygen/html/group__convolutions.html).

The [decoder overlay](../../../../runtime/qtt_runtime/miopen_860m.py) calls that specific stock solution directly. It checks the DLL SHA-256, the eight-layer signature, BF16 shapes, stream and workspace. It leaves a layer on PyTorch when both candidate workspaces fit, since short utterances can have a different winner. An unrecognized library, explicit MIOpen solver overrides or unavailable setup leave the decoder on PyTorch. No changes are made to global driver settings, tuning databases or model files. A failed first-frame or growth check suppresses the decoder shortcut on the whole official retry. Errors from an actual native execution are surfaced.

[Isolated direct calls](immediate.json) matched all control hashes. Times for A, A, B, C and A were 1.38, 0.57, 0.91, 0.92 and 0.75 s after handle preparation. Those timings omit the cost of preparing the handle and should not be used as a cold speedup ratio. The paired and worker tests include the overlapping setup in the first generation. The workspace guard was added after the initial paired observations. It retains all eight calls for A, B and C. The worker tests below exercise the final guard, including ambiguous short lengths.

## Final checks on the Studio path

The [worker harness](../../scripts/check_860m_studio.py) used an isolated checkout of the Studio changes and temporary media directories. Durations below are the public synthesis call including waveform generation. They exclude model loading, worker launch and pre-session setup, audio file writes and loudness matching. Each batch starts a new worker.

| F01 candidate | Audio length | Prior worker (s) | v2 worker (s) | PCM / official |
| --- | ---: | ---: | ---: | --- |
| A | 14.48 s | 59.65 | 38.14 | identical |
| B | 16.32 s | 48.65 | 24.94 | identical |
| C | 15.60 s | 42.61 | 23.29 | identical |
| Repeat A | 14.48 s | 26.87 | 22.12 | identical |

The [v2 A/B/C batch](studio-casting.json) took 86.37 s in aggregate against [150.90 s on v1](../gfx1152-f4/studio-casting.json) and [384.00 s on the historical official worker](../gfx1152-studio/studio.json). These are separate sessions, with potentially different tuning and system load. All four v2 calls ended at EOS and matched the official 24 kHz float32 [PCM controls](../gfx1152-f2/casting-control.json). No graph fallbacks occurred. All remained pending human review.

- [VoiceDesign](studio-design.json) matched the stored official codes, PCM and final GPU RNG for both seeds (28 and 27 frames). Six of the eight target convolutions used immediate mode. The two 768-channel layers allowed competing solvers and stayed on PyTorch. Corrupting the first step triggered a whole-request retry. Both the retry and the following official request recorded zero immediate calls, with identical PCM and final CPU and device RNG to the healthy call.
- [Base ICL](studio-base.json) passed both seeds (25 and 24 new frames) with eight immediate calls each. The reference prefix is part of decoding but excluded from the new-code hash. The additional 286-token input matched the official first 16 generated frames and final CPU and device RNG. That prefix test stops before decoding.
- [Growth and reuse](growth.json) matched codes and CPU and GPU RNG across 127 → 255 → 512 → 1,024 cache transitions. A fault after five valid replays triggered a complete retry and disabled F4 in that worker.
- [Attention sweep](sdpa.json) checked every valid length from 1 to 1,024 plus 280 calls on live model tensors. The fused path had zero BF16 differences, while the unmodified static padding changed 44 BF16 outputs on the live sample. The smallest bucket uses the existing attention routine.

The original graph guard still compares only the first complete decode step and the first after each cache expansion. It does not inspect every subsequent frame or duplicate waveform synthesis at runtime. Unknown libraries, numerical changes on unseen inputs, hardware load and other driver or tuning configurations can affect coverage or speed. These are measured results for the named fixtures, with listening quality left to human review.

## Reproduction

Use the Studio Python environment on Windows and a single serial worker. Follow the [pinned overlay instructions](../../../../runtime/README.md), with both snapshots already in `VDS_MODELS/<revision>`. Set `PYTHONPATH` to the directory containing the assembled runtime. Run from the ROCm repository root with a sibling Studio checkout supporting `860m-f4-v2`. The audit command needs only the standard library.

```powershell
$s = "research/QTT-GRAPH-1.1/scripts"
$c = "$s/../evidence/gfx1152-f2"
python "$s/audit_860m_v2.py" -v
$env:PYTHONPATH = "$env:PYTHONPATH;$(Resolve-Path ..\VoiceDesignStudio);$(Resolve-Path $s)"
$env:HF_HUB_OFFLINE = "1"
$out = Join-Path $env:TEMP ("f4-v2-" + [guid]::NewGuid())
New-Item -ItemType Directory $out | Out-Null
$ref = "$out/probe-reference.wav"
python -m unittest -v check_860m_v2 check_860m_f4_guard check_860m_guard
python "$s/probe_studio.py" --kind VoiceDesign --out "$out/reference.json"
python "$s/bench_860m_pairs.py" --out "$out/pairs.json"
python "$s/bench_860m_fused.py" --out "$out/operations.json"
python "$s/isolate_860m_sdpa.py" --v2 --out "$out/sdpa.json"
python "$s/compare_860m_v2.py" --out "$out/compare.json"
python "$s/check_860m_growth.py" --v2 --out "$out/growth.json"
foreach ($case in "design","base","casting") {
    $control = if ($case -eq "casting") { "casting-control" } else { $case }
    python "$s/check_860m_studio.py" $case --v2 --reference $ref --control "$c/$control.json" --out "$out/studio-$case.json"
}
```

For the optional decoder study, use a fresh shell with the same paths, no solver overrides and no other active jobs. Each call uses a new process. Keep generated tensors and the synthetic reference outside Git. The FAST experiment deliberately reproduces mismatches. Only the diagnostic process should receive this override.

```powershell
python "$s/bench_860m_decode.py" collect --cache $out
python "$s/bench_860m_decode.py" stock --cache $out
python "$s/bench_860m_decode.py" immediate --cache $out
python "$s/bench_860m_decode.py" stock --cache $out --trace
$previous = $env:MIOPEN_FIND_MODE
try {
    $env:MIOPEN_FIND_MODE = "FAST"
    python "$s/bench_860m_decode.py" fast --cache $out
    python "$s/bench_860m_decode.py" fast --cache $out --trace
} finally {
    $env:MIOPEN_FIND_MODE = $previous
}
```

For solver diagnostics repeat the two `--trace` runs with `MIOPEN_ENABLE_LOGGING=1` and `MIOPEN_LOG_LEVEL=6` in the diagnostic shell. Compare each forward/backward-data algorithm between layer markers. The recorded workspace limits come from the stock solver evaluation messages. Verbose traces contain machine-specific paths and addresses, so only the filtered decisions, shape metadata and SHA-256 digests are included. The isolated measurements, worker trials and reverse-order pairs are separate runs.
