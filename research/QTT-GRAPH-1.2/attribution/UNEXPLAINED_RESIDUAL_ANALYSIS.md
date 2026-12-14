# UNEXPLAINED_RESIDUAL_ANALYSIS — QTT-GRAPH-1.2 / R3-06

## The numbers

| comparison | wall saved | explained by measured GPU span + gap | residual | residual share |
|---|---|---|---|---|
| B1 → F2 | 10.534 s | 10.303 s | **0.231 s** | 2.2 % |
| B1 → F4 | 12.673 s | 12.370 s | **0.303 s** | 2.4 % |

Residual per frame: 0.303 s / 227 = **1.33 ms/frame**.

## What the residual cannot be

* **not kernel work**: kernel time is measured independently (41.541 ms/frame) and its difference between the
  modes is zero by construction (same kernels, bit-identical output);
* **not measurement resolution**: the CUDA-event resolution is <1 µs and the event pair brackets every frame;
* **not the graph capture cost**: the compared runs are steady-state reps (rep ≥ 1); the capture cost is charged
  separately (+1.56 s first generation, 0.529 s measured capture).

## What it plausibly is (hypotheses, not claims)

1. **Prefill**: one forward pass over the prompt per generation; its GPU time sits outside the per-frame marks
   and is identical in all modes, so it cancels — unless the *wall* attributed to it differs because the marks
   start at the first generated frame (they do). This contributes 0 to the difference.
2. **Speech-tokenizer decode**: the vocoder runs once per generation, after the talker loop, with a different
   number of kernels but the same input length (227 frames) in every mode; again expected to cancel.
3. **Clock drift / thermal state between the compared runs**: the B1 and F4 timelines come from different
   processes (t2 runs) executed minutes apart; the GPU clock is not readable on this host, so a ~1 % drift
   between runs is not detectable and would appear exactly as a small residual.
4. **Host-side bookkeeping differences** (Python object churn, allocator calls) that the frame marks attribute
   to the inter-frame gap but that the profiler-instrumented counts cannot quantify reliably.

## Decision

The residual is reported as unexplained (2.2–2.4 %). It is not redistributed over the mechanisms, and no
attempt is made to reach 100 % by assumption. With 97.6 % of a 12.7 s saving explained by a directly measured
GPU-time term, the conclusion does not depend on how the residual is attributed.
