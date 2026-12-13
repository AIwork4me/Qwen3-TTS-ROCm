# QTT-GRAPH-1.0 — R8 head-to-head (real audio, interleaved, multi-process)

Statistics over all samples of all processes. CI = bootstrap 95% of the median. Speedup = median generation time of B1 / backend (same model + scenario).

| Model | Scenario | Backend | n | Generation time s (median [95% CI]) | Audio s | Real-time speed × | Speedup vs B1 [95% CI] | ms/frame | Peak VRAM GB (alloc / reserved) | Bit-exact vs B1 | Cold capture |
|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base_short | B2 official (transformers eager attention) | 2 | 39.463 [39.219, 39.707] | 18.68 | 0.4733 | 0.76 [0.6744, 0.8153] | 87.59 | 4.7 / 5.2 | no (0/2) | 0 run(s), 0 ms |
| base | base_short | B1 official (sdpa + MATH backend) | 4 | 29.994 [26.614, 32.174] | 17.6 | 0.5997 | 1.0 (reference) | 68.71 | 5.7 / 6.7 | reference | — |
| base | base_short | F2 / H1 predictor graph | 4 | 12.249 [11.582, 12.922] | 17.6 | 1.4364 | 2.449 [2.1534, 2.6882] | 28.02 | 5.7 / 6.3 | YES (4/4) | 0 run(s), 0 ms |
| base | base_short | F4 / H3 full graph (one graph per frame) | 4 | 8.63 [8.216, 9.043] | 17.6 | 2.0395 | 3.476 [3.0839, 3.8219] | 19.74 | 5.7 / 6.3 | YES (4/4) | 0 run(s), 0 ms |
| base | base_short | F5 / H4 hybrid (per request) | 4 | 8.825 [8.559, 9.051] | 17.6 | 1.9979 | 3.399 [3.0158, 3.6625] | 20.2 | 5.7 / 6.3 | YES (4/4) | 2 run(s), 313 ms |
| base | base_tech | B2 official (transformers eager attention) | 2 | 82.399 [80.601, 84.197] | 41.56 | 0.5045 | 0.829 [0.7949, 0.8652] | 111.87 | 4.8 / 5.5 | no (0/2) | 0 run(s), 0 ms |
| base | base_tech | B1 official (sdpa + MATH backend) | 4 | 68.28 [65.642, 71.126] | 41.96 | 0.6145 | 1.0 (reference) | 92.09 | 5.8 / 6.6 | reference | — |
| base | base_tech | F2 / H1 predictor graph | 4 | 29.25 [28.407, 30.414] | 41.96 | 1.4345 | 2.334 [2.2187, 2.4525] | 39.45 | 5.8 / 6.7 | YES (4/4) | 0 run(s), 0 ms |
| base | base_tech | F4 / H3 full graph (one graph per frame) | 4 | 20.947 [20.361, 21.465] | 41.96 | 2.0035 | 3.26 [3.1196, 3.4174] | 28.24 | 5.8 / 6.7 | YES (4/4) | 2 run(s), 323 ms |
| base | base_tech | F5 / H4 hybrid (per request) | 4 | 20.943 [20.346, 21.451] | 41.96 | 2.0039 | 3.26 [3.1207, 3.4193] | 28.24 | 5.8 / 6.7 | YES (4/4) | 2 run(s), 326 ms |
| voice-design | vd_long | B1 official (sdpa + MATH backend) | 1 | 306.96 [306.96, 306.96] | 197.6 | 0.6437 | 1.0 (reference) | 124.28 | 5.7 / 6.1 | reference | — |
| voice-design | vd_long | F4 / H3 full graph (one graph per frame) | 1 | 114.724 [114.724, 114.724] | 198.08 | 1.7266 | 2.676 [2.6756, 2.6756] | 46.33 | 6.0 / 7.1 | no (0/1) | 1 run(s), 568 ms |
| voice-design | vd_long | F5 / H4 hybrid (per request) | 1 | 112.212 [112.212, 112.212] | 198.08 | 1.7652 | 2.736 [2.7355, 2.7355] | 45.32 | 7.1 / 8.4 | no (0/1) | 1 run(s), 910 ms |
| voice-design | vd_short | B2 official (transformers eager attention) | 3 | 35.228 [31.374, 37.663] | 16.48 | 0.4694 | 0.737 [0.6494, 0.8389] | 170.42 | 4.9 / 5.1 | no (0/3) | 0 run(s), 0 ms |
| voice-design | vd_short | B1 official (sdpa + MATH backend) | 8 | 25.971 [24.007, 26.568] | 16.08 | 0.6597 | 1.0 (reference) | 121.27 | 5.5 / 5.8 | reference | — |
| voice-design | vd_short | control: lean loop (no graph) | 6 | 24.075 [23.4145, 25.9975] | 16.08 | 0.6678 | 1.079 [0.9644, 1.1133] | 119.81 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_short | F2 / H1 predictor graph | 6 | 10.96 [10.745, 11.973] | 16.08 | 1.4673 | 2.37 [2.1041, 2.4476] | 54.52 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_short | F3 / H2 talker step graph | 6 | 21.197 [20.2775, 22.6125] | 16.08 | 0.7713 | 1.225 [1.1141, 1.2863] | 103.75 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_short | F4 / H3 full graph (one graph per frame) | 6 | 7.966 [7.748, 8.569] | 16.08 | 2.0299 | 3.26 [2.9408, 3.3722] | 39.42 | 5.1 / 5.6 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_short | F5 / H4 hybrid (per request) | 6 | 7.973 [7.7485, 8.8765] | 16.08 | 2.0018 | 3.257 [2.8634, 3.3738] | 39.97 | 5.2 / 5.6 | YES (6/6) | 2 run(s), 285 ms |
| voice-design | vd_tech | B2 official (transformers eager attention) | 3 | 38.163 [37.256, 42.182] | 17.92 | 0.4703 | 0.775 [0.6908, 0.8394] | 170.12 | 5.0 / 5.3 | no (0/3) | 0 run(s), 0 ms |
| voice-design | vd_tech | B1 official (sdpa + MATH backend) | 8 | 29.568 [28.437, 32.677] | 19.6 | 0.6565 | 1.0 (reference) | 121.87 | 5.7 / 6.1 | reference | — |
| voice-design | vd_tech | control: lean loop (no graph) | 6 | 29.392 [28.341, 29.6405] | 19.6 | 0.6654 | 1.006 [0.9762, 1.103] | 120.22 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_tech | F2 / H1 predictor graph | 6 | 13.284 [13.017, 13.387] | 19.6 | 1.4729 | 2.226 [2.1566, 2.4571] | 54.31 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_tech | F3 / H2 talker step graph | 6 | 25.039 [24.456, 26.035] | 19.6 | 0.7724 | 1.181 [1.1235, 1.2743] | 103.62 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_tech | F4 / H3 full graph (one graph per frame) | 6 | 9.536 [9.385, 9.7625] | 19.6 | 2.0337 | 3.101 [2.9822, 3.3901] | 39.34 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |
| voice-design | vd_tech | F5 / H4 hybrid (per request) | 6 | 9.515 [9.3775, 9.769] | 19.6 | 2.0347 | 3.107 [2.9885, 3.3863] | 39.33 | 5.2 / 5.8 | YES (6/6) | 0 run(s), 0 ms |

## Ranking 1 — bit-exact (codec tokens AND PCM identical to B1 for the same seed)

- base / base_short: **F4 / H3 full graph (one graph per frame)** — 3.476× [3.0839, 3.8219], 19.74 ms/frame, 2.0395× realtime
- base / base_short: **F5 / H4 hybrid (per request)** — 3.399× [3.0158, 3.6625], 20.2 ms/frame, 1.9979× realtime
- base / base_tech: **F4 / H3 full graph (one graph per frame)** — 3.26× [3.1196, 3.4174], 28.24 ms/frame, 2.0035× realtime
- base / base_tech: **F5 / H4 hybrid (per request)** — 3.26× [3.1207, 3.4193], 28.24 ms/frame, 2.0039× realtime
- voice-design / vd_short: **F4 / H3 full graph (one graph per frame)** — 3.26× [2.9408, 3.3722], 39.42 ms/frame, 2.0299× realtime
- voice-design / vd_short: **F5 / H4 hybrid (per request)** — 3.257× [2.8634, 3.3738], 39.97 ms/frame, 2.0018× realtime
- voice-design / vd_tech: **F5 / H4 hybrid (per request)** — 3.107× [2.9885, 3.3863], 39.33 ms/frame, 2.0347× realtime
- voice-design / vd_tech: **F4 / H3 full graph (one graph per frame)** — 3.101× [2.9822, 3.3901], 39.34 ms/frame, 2.0337× realtime
- base / base_short: **F2 / H1 predictor graph** — 2.449× [2.1534, 2.6882], 28.02 ms/frame, 1.4364× realtime
- voice-design / vd_short: **F2 / H1 predictor graph** — 2.37× [2.1041, 2.4476], 54.52 ms/frame, 1.4673× realtime
- base / base_tech: **F2 / H1 predictor graph** — 2.334× [2.2187, 2.4525], 39.45 ms/frame, 1.4345× realtime
- voice-design / vd_tech: **F2 / H1 predictor graph** — 2.226× [2.1566, 2.4571], 54.31 ms/frame, 1.4729× realtime
- voice-design / vd_short: **F3 / H2 talker step graph** — 1.225× [1.1141, 1.2863], 103.75 ms/frame, 0.7713× realtime
- voice-design / vd_tech: **F3 / H2 talker step graph** — 1.181× [1.1235, 1.2743], 103.62 ms/frame, 0.7724× realtime
- voice-design / vd_short: **control: lean loop (no graph)** — 1.079× [0.9644, 1.1133], 119.81 ms/frame, 0.6678× realtime
- voice-design / vd_tech: **control: lean loop (no graph)** — 1.006× [0.9762, 1.103], 120.22 ms/frame, 0.6654× realtime

## Ranking 2 — scientifically quality-qualified non-exact backends

- none: no non-exact backend has passed human listening review (and no ASR / speaker-similarity evaluator is installed in this environment, so CER/WER could not be measured either).

## Ranking 3 — non-exact, pending human review (Tier B at best)

- voice-design / vd_long: F5 / H4 hybrid (per request) — 2.736× (0/1 records bit-exact vs B1)
- voice-design / vd_long: F4 / H3 full graph (one graph per frame) — 2.676× (0/1 records bit-exact vs B1)
- base / base_tech: B2 official (transformers eager attention) — 0.829× (0/2 records bit-exact vs B1)
- voice-design / vd_tech: B2 official (transformers eager attention) — 0.775× (0/3 records bit-exact vs B1)
- base / base_short: B2 official (transformers eager attention) — 0.76× (0/2 records bit-exact vs B1)
- voice-design / vd_short: B2 official (transformers eager attention) — 0.737× (0/3 records bit-exact vs B1)
- B2 official (transformers *eager* attention): itself not bit-exact vs B1 — base/base_short: 0/2 equal; base/base_tech: 0/2 equal; voice-design/vd_short: 0/3 equal; voice-design/vd_tech: 0/3 equal

## Break-even of the one-time graph capture (frames)

- base / base_short / F5 / H4 hybrid (per request): ~6.5 frames (capture 313 ms, saves 20.2 vs B1)
- base / base_tech / F4 / H3 full graph (one graph per frame): ~5.1 frames (capture 323 ms, saves 28.2 vs B1)
- base / base_tech / F5 / H4 hybrid (per request): ~5.1 frames (capture 326 ms, saves 28.2 vs B1)
- voice-design / vd_long / F4 / H3 full graph (one graph per frame): ~7.3 frames (capture 568 ms, saves 46.3 vs B1)
- voice-design / vd_long / F5 / H4 hybrid (per request): ~11.5 frames (capture 910 ms, saves 45.3 vs B1)
- voice-design / vd_short / F5 / H4 hybrid (per request): ~3.5 frames (capture 285 ms, saves 40.0 vs B1)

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
