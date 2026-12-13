# QTT-GRAPH-1.0 — R8 head-to-head (real audio, interleaved, multi-process)

Statistics over all complete formal samples of all processes. Speedup (primary) = PAIRED median (B1 wall / backend wall, same model+scenario+seed+process); CI95 = bootstrap over pairs.
Ratio-of-medians kept as secondary point estimate. CI = N/A for single samples.

| Model | Scenario | Backend | n | Generation time s (median [95% CI]) | Audio s | Real-time speed × | Speedup vs B1, paired [95% CI] (ratio-of-medians) | ms/frame | Peak VRAM GB (alloc / reserved) | Bit-exact vs B1 | Cold capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base_short | B2 official (transformers eager attention) | 2 | 39.463 [39.219, 39.707] | 18.68 | 0.4733 | 0.66 [0.6341, 0.6866] (0.674) | 87.59 | 4.7 / 5.2 | no (0/2) | 0 run(s), 0 ms |
| base | base_short | B1 official (sdpa + MATH backend) | 19 | 26.614 [25.325, 27.263] | 17.12 | 0.6746 | 1.0 (reference) | 60.44 | 5.7 / 6.7 | reference | — |
| base | base_short | F2 / H1 predictor graph | 4 | 12.249 [11.582, 12.922] | 17.6 | 1.4364 | 2.399 [2.2562, 2.6481] (2.173) | 28.02 | 5.7 / 6.3 | YES (4/4) | 0 run(s), 0 ms + warmup 213 ms |
| base | base_short | F4 / H3 full graph (one graph per frame) | 19 | 8.701 [8.484, 9.3] | 17.12 | 1.9757 | 2.929 [2.9187, 2.9892] (3.059) | 20.19 | 5.7 / 6.3 | YES (19/19) | 0 run(s), 0 ms + warmup 336 ms |
| base | base_short | F5 / H4 hybrid (per request) | 4 | 8.825 [8.559, 9.051] | 17.6 | 1.9979 | 3.397 [3.1095, 3.5663] (3.016) | 20.2 | 5.7 / 6.3 | YES (4/4) | 2 run(s), 313 ms + warmup 201 ms |
| base | base_tech | B2 official (transformers eager attention) | 2 | 82.399 [80.601, 84.197] | 41.56 | 0.5045 | 0.759 [0.7514, 0.7657] (0.761) | 111.87 | 4.8 / 5.5 | no (0/2) | 0 run(s), 0 ms |
| base | base_tech | B1 official (sdpa + MATH backend) | 19 | 62.709 [61.961, 64.057] | 42.0 | 0.6726 | 1.0 (reference) | 84.13 | 5.8 / 6.6 | reference | — |
| base | base_tech | F2 / H1 predictor graph | 4 | 29.25 [28.407, 30.414] | 41.96 | 1.4345 | 2.325 [2.3102, 2.359] (2.144) | 39.45 | 5.8 / 6.7 | YES (4/4) | 0 run(s), 0 ms + warmup 213 ms |
| base | base_tech | F4 / H3 full graph (one graph per frame) | 19 | 21.455 [21.144, 22.034] | 42.0 | 1.9559 | 2.889 [2.8528, 2.9262] (2.923) | 28.88 | 5.8 / 6.7 | YES (19/19) | 7 run(s), 323 ms + warmup 336 ms |
| base | base_tech | F5 / H4 hybrid (per request) | 4 | 20.943 [20.346, 21.451] | 41.96 | 2.0039 | 3.271 [3.188, 3.3362] (2.994) | 28.24 | 5.8 / 6.7 | YES (4/4) | 2 run(s), 326 ms + warmup 201 ms |
| voice-design | vd_short | B2 official (transformers eager attention) | 3 | 35.228 [31.374, 37.663] | 16.48 | 0.4694 | 0.738 [0.6494, 0.7652] (0.713) | 170.42 | 4.9 / 5.1 | no (0/3) | 0 run(s), 0 ms |
| voice-design | vd_short | B1 official (sdpa + MATH backend) | 26 | 25.122 [24.153, 25.721] | 16.08 | 0.6646 | 1.0 (reference) | 120.37 | 5.5 / 5.8 | reference | — |
| voice-design | vd_short | control: lean loop (no graph) | 6 | 24.075 [23.4145, 25.9975] | 16.08 | 0.6678 | 1.011 [1.002, 1.1424] (1.043) | 119.81 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_short | F2 / H1 predictor graph | 6 | 10.96 [10.745, 11.973] | 16.08 | 1.4673 | 2.248 [2.1847, 2.4489] (2.292) | 54.52 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms + warmup 221 ms |
| voice-design | vd_short | F3 / H2 talker step graph | 6 | 21.197 [20.2775, 22.6125] | 16.08 | 0.7713 | 1.167 [1.1341, 1.319] (1.185) | 103.75 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms + warmup 127 ms |
| voice-design | vd_short | F4 / H3 full graph (one graph per frame) | 24 | 8.203 [8.031, 8.689] | 16.08 | 1.9867 | 2.988 [2.94, 3.0635] (3.063) | 40.27 | 5.1 / 5.6 | YES (24/24) | 0 run(s), 0 ms + warmup 345 ms |
| voice-design | vd_short | F5 / H4 hybrid (per request) | 6 | 7.973 [7.7485, 8.8765] | 16.08 | 2.0018 | 3.127 [2.948, 3.3544] (3.151) | 39.97 | 5.2 / 5.6 | YES (6/6) | 2 run(s), 285 ms + warmup 209 ms |
| voice-design | vd_tech | B2 official (transformers eager attention) | 3 | 38.163 [37.256, 42.182] | 17.92 | 0.4703 | 0.773 [0.7065, 0.782] (0.772) | 170.12 | 5.0 / 5.3 | no (0/3) | 0 run(s), 0 ms |
| voice-design | vd_tech | B1 official (sdpa + MATH backend) | 26 | 29.46 [28.82, 29.9525] | 19.6 | 0.6596 | 1.0 (reference) | 121.28 | 5.7 / 6.1 | reference | — |
| voice-design | vd_tech | control: lean loop (no graph) | 6 | 29.392 [28.341, 29.6405] | 19.6 | 0.6654 | 1.007 [0.9982, 1.1413] (1.002) | 120.22 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_tech | F2 / H1 predictor graph | 6 | 13.284 [13.017, 13.387] | 19.6 | 1.4729 | 2.264 [2.1909, 2.4692] (2.218) | 54.31 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms + warmup 221 ms |
| voice-design | vd_tech | F3 / H2 talker step graph | 6 | 25.039 [24.456, 26.035] | 19.6 | 0.7724 | 1.154 [1.1456, 1.3445] (1.177) | 103.62 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms + warmup 127 ms |
| voice-design | vd_tech | F4 / H3 full graph (one graph per frame) | 24 | 9.832 [9.655, 9.894] | 19.6 | 1.987 | 2.981 [2.9152, 3.034] (2.996) | 40.26 | 5.2 / 5.8 | YES (24/24) | 0 run(s), 0 ms + warmup 345 ms |
| voice-design | vd_tech | F5 / H4 hybrid (per request) | 6 | 9.515 [9.3775, 9.769] | 19.6 | 2.0347 | 3.154 [3.0234, 3.4106] (3.096) | 39.33 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms + warmup 209 ms |

## Quarantined files (never pooled into statistics)

```json
[
 {
  "file": "h2h_voice-design_sdpa_math_long.json",
  "max_new_tokens": 4096,
  "reason": "smoke/truncated run quarantined (QTS06)"
 }
]
```

## Ranking 1 — bit-exact (codec tokens AND PCM identical to B1 for the same seed)

- base / base_short: **F5 / H4 hybrid (per request)** — 3.397× [3.1095, 3.5663], 20.2 ms/frame, 1.9979× realtime
- base / base_tech: **F5 / H4 hybrid (per request)** — 3.271× [3.188, 3.3362], 28.24 ms/frame, 2.0039× realtime
- voice-design / vd_tech: **F5 / H4 hybrid (per request)** — 3.154× [3.0234, 3.4106], 39.33 ms/frame, 2.0347× realtime
- voice-design / vd_short: **F5 / H4 hybrid (per request)** — 3.127× [2.948, 3.3544], 39.97 ms/frame, 2.0018× realtime
- voice-design / vd_short: **F4 / H3 full graph (one graph per frame)** — 2.988× [2.94, 3.0635], 40.27 ms/frame, 1.9867× realtime
- voice-design / vd_tech: **F4 / H3 full graph (one graph per frame)** — 2.981× [2.9152, 3.034], 40.26 ms/frame, 1.987× realtime
- base / base_short: **F4 / H3 full graph (one graph per frame)** — 2.929× [2.9187, 2.9892], 20.19 ms/frame, 1.9757× realtime
- base / base_tech: **F4 / H3 full graph (one graph per frame)** — 2.889× [2.8528, 2.9262], 28.88 ms/frame, 1.9559× realtime
- base / base_short: **F2 / H1 predictor graph** — 2.399× [2.2562, 2.6481], 28.02 ms/frame, 1.4364× realtime
- base / base_tech: **F2 / H1 predictor graph** — 2.325× [2.3102, 2.359], 39.45 ms/frame, 1.4345× realtime
- voice-design / vd_tech: **F2 / H1 predictor graph** — 2.264× [2.1909, 2.4692], 54.31 ms/frame, 1.4729× realtime
- voice-design / vd_short: **F2 / H1 predictor graph** — 2.248× [2.1847, 2.4489], 54.52 ms/frame, 1.4673× realtime
- voice-design / vd_short: **F3 / H2 talker step graph** — 1.167× [1.1341, 1.319], 103.75 ms/frame, 0.7713× realtime
- voice-design / vd_tech: **F3 / H2 talker step graph** — 1.154× [1.1456, 1.3445], 103.62 ms/frame, 0.7724× realtime
- voice-design / vd_short: **control: lean loop (no graph)** — 1.011× [1.002, 1.1424], 119.81 ms/frame, 0.6678× realtime
- voice-design / vd_tech: **control: lean loop (no graph)** — 1.007× [0.9982, 1.1413], 120.22 ms/frame, 0.6654× realtime

## Ranking 2 — scientifically quality-qualified non-exact backends

- none: no non-exact backend has passed human listening review (and no ASR / speaker-similarity evaluator is installed in this environment, so CER/WER could not be measured either).

## Ranking 3 — non-exact, pending human review (Tier B at best)

- voice-design / vd_tech: B2 official (transformers eager attention) — 0.773× (0/3 records bit-exact vs B1)
- base / base_tech: B2 official (transformers eager attention) — 0.759× (0/2 records bit-exact vs B1)
- voice-design / vd_short: B2 official (transformers eager attention) — 0.738× (0/3 records bit-exact vs B1)
- base / base_short: B2 official (transformers eager attention) — 0.66× (0/2 records bit-exact vs B1)
- B2 official (transformers *eager* attention): itself not bit-exact vs B1 — base/base_short: 0/2 equal; base/base_tech: 0/2 equal; voice-design/vd_short: 0/3 equal; voice-design/vd_tech: 0/3 equal

## Break-even of the one-time graph capture (frames)

- base / base_short / F2 / H1 predictor graph: ~6.6 frames
- base / base_short / F4 / H3 full graph (one graph per frame): ~8.3 frames
- base / base_short / F5 / H4 hybrid (per request): ~7.8 frames
- base / base_tech / F2 / H1 predictor graph: ~4.8 frames
- base / base_tech / F4 / H3 full graph (one graph per frame): ~5.8 frames
- base / base_tech / F5 / H4 hybrid (per request): ~5.8 frames
- voice-design / vd_short / F2 / H1 predictor graph: ~3.4 frames
- voice-design / vd_short / F3 / H2 talker step graph: ~7.6 frames
- voice-design / vd_short / F4 / H3 full graph (one graph per frame): ~4.3 frames
- voice-design / vd_short / F5 / H4 hybrid (per request): ~3.5 frames
- voice-design / vd_tech / F2 / H1 predictor graph: ~3.3 frames
- voice-design / vd_tech / F3 / H2 talker step graph: ~7.2 frames
- voice-design / vd_tech / F4 / H3 full graph (one graph per frame): ~4.3 frames
- voice-design / vd_tech / F5 / H4 hybrid (per request): ~2.5 frames

## B2 (eager attention) vs B1 (MATH backend) — two official configurations

```
{
 "base/base_short": {
  "bit_exact_vs_B1": false,
  "equal_records": 0,
  "n": 2
 },
 "base/base_tech": {
  "bit_exact_vs_B1": false,
  "equal_records": 0,
  "n": 2
 },
 "voice-design/vd_short": {
  "bit_exact_vs_B1": false,
  "equal_records": 0,
  "n": 3
 },
 "voice-design/vd_tech": {
  "bit_exact_vs_B1": false,
  "equal_records": 0,
  "n": 3
 }
}
```
