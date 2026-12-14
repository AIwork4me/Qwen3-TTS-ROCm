# Radeon 860M · restoring exact F4 decoding and measuring BF16 projections

**Follow-up** · The [v2 evaluation](../gfx1152-f4-v2/README.md) covers small operations, two-vector alternatives, waveform initialization and a new set of reversed-order comparisons. This page records v1.

**2026-12-14 · Checked F4 reached 2.53× in one warm F01 A comparison.** The public generation call fell from 68.88 to 27.26 s. All four worker recordings matched the official PCM hashes. The first A in a fresh Studio job took 59.65 s. This result falls short of 3×. See the [paired measurements](#full-waveform-comparisons) and [worker checks](#guard-behavior-and-studio-checks).

Windows 11 x64 · Ryzen AI 7 PRO 350 · Radeon 860M (gfx1152) · driver 32.0.22032.14003 · torch 2.14.0+rocm10.2.0 · HIP 7.17.26434 · Transformers 4.57.3 · qwen-tts 0.1.1. The two 1.7B Studio snapshots and the original official controls are listed with the [F2 results](../gfx1152-f2/README.md). Each control uses the same seed, reference, parameters and prompt as its candidate. This is a separate implementation from the [PyTorch-only 7900 XTX study](../../../QTT-GRAPH-1.1-S/FINAL_REPORT.md). The new speed path uses a custom HIP kernel compiled locally with HIPRTC.

## The first difference

The old F4 graph changed sampled codes on [two Studio fixtures](../gfx1152-studio/README.md) and on the [1.1-S casting prefix](../gfx1152-f2/prefix.json). Static eager decoding reproduced the discrepancy with replay disabled. The [attention probe](../../scripts/isolate_860m_sdpa.py) now isolates the value product on the real first ten frames of that casting prompt. The same query, key and value tensors from each official layer feed all variants, preventing autoregressive feedback from confounding the result.

- At the **first decode frame, third layer**, 269 valid KV positions padded to 512 preserved all the valid attention scores and softmax outputs. The final FP32 weighted sum differed at 969 positions and one difference survived BF16 rounding.
- Across 280 layer calls, naive padding changed **44 BF16 values**. The corrected implementation changed **zero**. The [raw counts](sdpa-order.json) include a second test with one random fixture at every KV length from 1 to 1,024. Naive padding changed 109 BF16 outputs across the sweep. The corrected path matched all lengths.
- On this stack the reduction depends on the length range and on the final incomplete group of eight. The implementation preserves the original key order through softmax. For the value product it packs the complete groups first, inserts zero-probability slots, then appends up to seven remaining entries in the order used by the unpadded product. Group boundaries are computed on device every step. Capacity changes at 128, 256 and 513 valid positions. Beyond 1,024 the checked worker retries the whole request using the official implementation.

This is a measured property of this stack. A different BLAS selection or architecture can change the reduction order. No general platform or GQA allowlist was modified.

## Where the time went

With only the attention fix, the [second F01 A call](f4-f01.json) took 56.91 s versus a previous 56.14 s for F2. The [short Design](f4-design.json) and [Base](f4-base.json) calls also matched all stored control hashes. These runs establish parity. They are unsuitable for speed claims because shape tuning and concurrent diagnostic probes affect cold runs.

[Projection timings](gemv.json) use graphs of independent synthetic BF16 matrices larger in aggregate than a single weight matrix. The reported GB/s is calculated by dividing logical weight bytes by wall time. We did not measure memory-controller traffic. Timings use twelve replays after warming. There are 346,112 output values in nine matrix shapes.

- The official path delivered 18.34–29.58 GB/s. A transposed storage layout improved throughput for some shapes but changed 44 values. It is excluded.
- The new kernel reads eight adjacent BF16 weights per lane. One 32-lane wave processes a row. It keeps 256 FP32 partial sums in the observed original order, combines halves down to one and rounds to BF16 once. It delivered 51.33–84.85 GB/s with zero mismatches. For a 6144 × 2048 projection the measured time fell from 992.13 µs to 296.60 µs.
- Matrix multiply with more than one input vector and biased layers stay on their existing implementation. The kernel runs only in captured single-vector projections. The original BF16 weights, prefill, sampling policy and speech tokenizer remain in place. The reduction was inferred empirically. Test equality is limited to the measured cases.


[Weight accounting](projections.json) applies the shape timings to the two 1.7B snapshots. The talker has 28 layers with seven projections each and one output head. The predictor runs 15 times per frame. The first input contains two vectors and stays on the library path. Each subsequent step has five layers with seven projections each and a head. The biased input projection is excluded.

| Per frame | Calls | Logical BF16 weight GB | Stock estimate (ms) | HIP estimate (ms) |
| --- | ---: | ---: | ---: | ---: |
| Talker | 197 | 2.83 | 107.90 | 37.29 |
| Predictor | 504 | 2.26 | 103.13 | 34.16 |
| Combined | 701 | 5.09 | 211.02 | 71.46 |

This simple model multiplies counts by the isolated means. Caches, clock changes, other kernels and contention affect real execution. The counts describe logical reads, with repeated weights counted again, and the estimate excludes attention, the initial predictor pair, other operations and waveform decoding. It explains why cutting launch overhead alone leaves a large fraction of the original time on the 860M.

[Attention timings](attention.json) isolate 28 layers of synthetic tensors in one graph, excluding projections, cache writes and per-step layout construction. The aligned implementation first duplicated eight KV heads into sixteen. Treating adjacent queries as two rows per KV head avoids duplicating keys and values and reduces FP32 temporary traffic. For a 512-row cache with 269 valid positions, the total fell from 23.60 to 11.34 ms. At 448 valid positions, it fell from 23.06 to 10.70 ms. All four sampled inputs matched the expanded implementation. The grouped path also passed the full length sweep and live attention tests above. Capacity 127 uses the original attention.

## Full waveform comparisons

F01 A uses the same public Studio example, seed 3185854025 and sampling parameters as the [previous worker](../gfx1152-f2/f01.json). All rows generated 181 frames and 347,520 float32 samples (14.48 s, 24 kHz). Every row matched the stored official codec, PCM and final GPU random state. Accelerated rows had one replay per generated frame with no fallback. Two separate Python processes ran the following schedules, top to bottom.

| Experiment | First F4 (s) | F2 (s) | Official (s) | Reused F4 (s) | Official / reused F4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [Aligned + HIP, expanded heads, no F4 guard](v-f01.json) | 57.71 | 54.42 | 68.24 | 27.38 | 2.49× |
| [Aligned + HIP, grouped heads, checked F4](checked-f01.json) | 55.20 | 55.04 | 68.88 | 27.26 | 2.53× |

The second schedule includes the first-frame check in both F4 calls. F2 creates its graph during the measured call. Reused F4 saves 60.4% of the official generation time and 50.5% of the F2 time. A 3× result on this particular official control would require 22.96 s, another 4.30 s below this measurement. The change between schedules also includes differences in guard work and run conditions.

Synchronized wall time covers the public generation call including a codec observer and waveform decoding. Loading the model, writing files, loudness matching and human review are outside this interval. First calls include shape-specific initialization and graph creation (2.50 s of measured capture on the checked run). Each new Studio job starts a fresh worker. Reuse occurs within a job. Different waveform lengths can trigger additional tuning even within one job. During the Studio casting run MIOpen logged a missing LGBM metadata file and insufficient workspace for some candidate convolution solvers. Generation completed on GPU. The timing does not isolate the cost of these warnings or establish them as the cause of cold-start overhead.

These are individual observations on one machine, with warm F4 measured last. They do not estimate a population mean or a confidence interval. The [7900 XTX formal experiment](../../../QTT-GRAPH-1.1-S/FINAL_REPORT.md) used another GPU, a PyTorch-only implementation, multiple lengths and 60 pairs. Its 2.9536× geometric mean has a different scope. Here, the [short Design](v-design.json) and [short Base](v-base.json) pre-grouping HIP runs at seeds 101 and 991 are parity tests only. Their input sizes use capacity 127 throughout.

## What remains to reach 3×

This particular run needs another 23.76 ms per generated frame on average, including the fixed costs of synthesis. The grouped attention microbenchmark at 269 valid positions accounts for only 11.34 ms per frame. Even removing that entire isolated cost would fall short if all other costs stayed the same. If only the 701 projections improved, the simple timing model would have to fall from 71.46 to 47.70 ms per frame. This implies roughly 106.8 GB/s logical weight throughput, above the highest of the nine measured rates. The calculation estimates sensitivity to individual costs. It does not set a hardware limit. The next measurements should separate the predictor's first two-vector pass, the remaining normalization and sampling operations, and shape-dependent speech decoding before pursuing more kernel changes. A larger study should alternate order and repeat across workers, seeds and prompt lengths.

## Guard behavior and Studio checks

The [checked entry point](../../../../runtime/qtt_runtime/checked_860m.py) requires the F2 fingerprint, unchanged QTT core, a pinned revision, device 0, single-example sampling and FP32 math reductions. An unavailable compiler selects checked F2. An unsupported request runs officially. Unrelated device errors during execution propagate.

The first decode step of each utterance and the first after each cache growth are also run with a dynamic KV cache and the official predictor. The check compares codes, final hidden state, logits, and both CPU and device RNG state. It uses the actual prefix so far, without independently recomputing all previous steps. Mismatch triggers a whole-utterance retry from restored RNG state, then disables F4 for the rest of the worker. This guard samples steps. It cannot prove bit equality for all inputs or detect every later drift.

- [Expanded heads](grow.json) and [grouped heads](growth.json) both passed synthetic prompt sizes 122, 250 and 507, crossing 127 → 255, 255 → 512 and 512 → 1,024. The tests compare 12 generated frames and both final random states with official generation. Rebinding the smallest bucket passed. Corrupting the growth check after five replays triggered a full retry. The retry and subsequent official request matched the controls.
- [Studio VoiceDesign](studio-design.json) checks the saved PCM, end of speech and GPU RNG against the short official control, then checks a deliberately failed first frame and the next request. The CPU RNG is also compared between the three calls.
- [Studio Base](studio-base.json) checks the short ICL waveform and GPU RNG. The additional longer ICL test exercises grouped attention for 286 input tokens, comparing 16 generated frames including the same reference prefix in each hash and both final RNG states. This prefix test ends before waveform decoding.
- [Studio casting](studio-casting.json) runs the public example as A, B, C, then A again in one isolated worker. All four saved float32 PCM digests match the [original controls](../gfx1152-f2/casting-control.json). All end on EOS with no fallbacks and remain pending human review. Times in order were 59.65, 48.65, 42.61, 26.87 seconds. The first three calls took 150.90 s in total. The [historical official worker](../gfx1152-studio/studio.json) recorded 384.00 s for those same three seeds. These separate runs can differ in tuning, cache state and system load. The paired measurement above is more informative for speed. Only the synthetic measurements and digests are published. No audio or project data are included.

## Reproduction

To verify the committed hashes, replay counts and speed calculation without a GPU, use Python 3.10 or later and run `python research/QTT-GRAPH-1.1/scripts/audit_860m_f4.py -v`. This checks consistency of the recorded observations. To repeat inference, follow the steps below.

Use the [pinned runtime plus all four overlay files](../../../../runtime/README.md). Run in the Studio Python environment from the ROCm repository root. Set `VDS_MODELS` to the two local snapshots, `PYTHONPATH` to the directory containing the assembled `qtt_runtime` package and use the sibling Studio checkout with support for `860m-f4-v1`. Run serially on an idle 860M. The reference probe generates its own synthetic FLOAT WAV. Keep all recordings outside Git.

```powershell
$env:HF_HUB_OFFLINE = "1"
$s = "research/QTT-GRAPH-1.1/scripts"
$env:PYTHONPATH = "$env:PYTHONPATH;$(Resolve-Path ..\VoiceDesignStudio);$(Resolve-Path $s)"
$c = "$s/../evidence/gfx1152-f2"
$out = Join-Path $env:TEMP ("f4-" + [guid]::NewGuid())
New-Item -ItemType Directory $out | Out-Null
$ref = "$out/probe-reference.wav"
python -m unittest -v check_860m_f4_guard check_860m_guard
python "$s/probe_studio.py" --kind VoiceDesign --out "$out/reference.json"
python "$s/isolate_860m_sdpa.py" --out "$out/sdpa-order.json"
python "$s/bench_860m_gemv.py" --out "$out/gemv.json"
python "$s/estimate_860m_projections.py" "$out/gemv.json" --out "$out/projections.json"
python "$s/bench_860m_attention.py" --out "$out/attention.json"
foreach ($case in "design","base","f01") {
    python "$s/verify_860m_f4.py" $case --reference $ref --out "$out/f4-$case.json"
    $extra = @()
    if ($case -eq "f01") { $extra += "--compare" }
    python "$s/verify_860m_f4.py" $case --vector @extra --reference $ref --out "$out/v-$case.json"
}
python "$s/check_860m_growth.py" --out "$out/growth.json"
python "$s/verify_860m_f4.py" f01 --checked --compare --out "$out/checked-f01.json"
foreach ($case in "design","base","casting") {
    $control = if ($case -eq "casting") { "casting-control" } else { $case }
    python "$s/check_860m_studio.py" $case --f4 --reference $ref --control "$c/$control.json" --out "$out/studio-$case.json"
}
```

The growth script now uses the final grouped implementation. The earlier `grow.json` was collected before grouping. The historical F2-only Studio commands require only the original F2 overlay. Test workers use independent temporary directories and do not update a running Studio project.
