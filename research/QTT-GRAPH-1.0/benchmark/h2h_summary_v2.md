# QTT-GRAPH-1.1 — corrected formal statistics (QGC02, from the gated 121-record dataset)

Speedup = paired median (B1/candidate per seed & process); CI = bootstrap over pairs.
ms/frame = wall / GENERATED frames (Base ICL frames exclude the reference-prompt reconstruction).

| Model | Scenario | Backend | n | pairs | Gen s (median [CI]) | Audio s | Gen frames | ms/gen-frame | Realtime × | Speedup (paired [CI]) | ratio-of-med | Bit-exact |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| base | base_short | B1 官方（sdpa+MATH） | 4 | — | 29.994 [26.614, 32.174] | 17.6 | 220 | 133.68 | 0.5997 | — | — | reference |
| base | base_short | B2 官方（transformers eager） | 2 | 2 | 39.463 [39.219, 39.707] | 18.68 | 233 | 169.01 | 0.4733 | 0.796 [0.782, 0.8103] | 0.76 | 0/2 |
| base | base_short | F2 predictor 图 | 4 | 4 | 12.249 [11.582, 12.922] | 17.6 | 220 | 55.7 | 1.4364 | 2.399 [2.2562, 2.6481] | 2.449 | 4/4 |
| base | base_short | F4 融合单图 | 4 | 4 | 8.63 [8.216, 9.043] | 17.6 | 220 | 39.23 | 2.0395 | 3.402 [3.2393, 3.728] | 3.476 | 4/4 |
| base | base_short | F5 混合 | 4 | 4 | 8.825 [8.559, 9.051] | 17.6 | 220 | 40.05 | 1.9979 | 3.397 [3.1095, 3.5663] | 3.399 | 4/4 |
| base | base_tech | B1 官方（sdpa+MATH） | 4 | — | 68.28 [65.642, 71.126] | 41.96 | 524 | 130.21 | 0.6145 | — | — | reference |
| base | base_tech | B2 官方（transformers eager） | 2 | 2 | 82.399 [80.601, 84.197] | 41.56 | 519 | 158.6 | 0.5045 | 0.846 [0.8448, 0.8463] | 0.829 | 0/2 |
| base | base_tech | F2 predictor 图 | 4 | 4 | 29.25 [28.407, 30.414] | 41.96 | 524 | 55.77 | 1.4345 | 2.325 [2.3102, 2.359] | 2.334 | 4/4 |
| base | base_tech | F4 融合单图 | 4 | 4 | 20.947 [20.361, 21.465] | 41.96 | 524 | 39.93 | 2.0035 | 3.271 [3.1843, 3.3349] | 3.26 | 4/4 |
| base | base_tech | F5 混合 | 4 | 4 | 20.943 [20.346, 21.451] | 41.96 | 524 | 39.92 | 2.0039 | 3.271 [3.188, 3.3362] | 3.26 | 4/4 |
| voice-design | vd_long | B1 官方（sdpa+MATH） | 1 | — | 306.96 | 197.6 | 2470 | 124.28 | 0.6437 | — | — | reference |
| voice-design | vd_long | F4 融合单图 | 1 | 1 | 114.724 | 198.08 | 2476 | 46.33 | 1.7266 | 2.676 (single sample) | 2.676 | 0/1 |
| voice-design | vd_long | F5 混合 | 1 | 1 | 112.212 | 198.08 | 2476 | 45.32 | 1.7652 | 2.736 (single sample) | 2.736 | 0/1 |
| voice-design | vd_short | B1 官方（sdpa+MATH） | 8 | — | 25.971 [24.007, 26.568] | 16.08 | 201 | 121.27 | 0.6597 | — | — | reference |
| voice-design | vd_short | B2 官方（transformers eager） | 3 | 3 | 35.228 [31.374, 37.663] | 16.48 | 206 | 170.42 | 0.4694 | 0.738 [0.6494, 0.8468] | 0.737 | 0/3 |
| voice-design | vd_short | 对照：精简循环(无图) | 6 | 6 | 24.075 [23.4145, 25.9975] | 16.08 | 201 | 119.8 | 0.6678 | 1.011 [1.002, 1.1424] | 1.079 | 6/6 |
| voice-design | vd_short | F2 predictor 图 | 6 | 6 | 10.96 [10.745, 11.973] | 16.08 | 201 | 54.52 | 1.4673 | 2.248 [2.1847, 2.4489] | 2.37 | 6/6 |
| voice-design | vd_short | F3 talker 步图 | 6 | 6 | 21.197 [20.2775, 22.6125] | 16.08 | 201 | 103.75 | 0.7713 | 1.167 [1.1341, 1.319] | 1.225 | 6/6 |
| voice-design | vd_short | F4 融合单图 | 6 | 6 | 7.966 [7.748, 8.569] | 16.08 | 201 | 39.42 | 2.0299 | 3.128 [3.0534, 3.3575] | 3.26 | 6/6 |
| voice-design | vd_short | F5 混合 | 6 | 6 | 7.973 [7.7485, 8.8765] | 16.08 | 201 | 39.96 | 2.0018 | 3.127 [2.948, 3.3544] | 3.257 | 6/6 |
| voice-design | vd_tech | B1 官方（sdpa+MATH） | 8 | — | 29.568 [28.437, 32.677] | 19.6 | 245 | 121.87 | 0.6565 | — | — | reference |
| voice-design | vd_tech | B2 官方（transformers eager） | 3 | 3 | 38.163 [37.256, 42.182] | 17.92 | 224 | 170.12 | 0.4703 | 0.782 [0.6742, 0.7862] | 0.775 | 0/3 |
| voice-design | vd_tech | 对照：精简循环(无图) | 6 | 6 | 29.392 [28.341, 29.6405] | 19.6 | 245 | 120.22 | 0.6654 | 1.007 [0.9982, 1.1413] | 1.006 | 6/6 |
| voice-design | vd_tech | F2 predictor 图 | 6 | 6 | 13.284 [13.017, 13.387] | 19.6 | 245 | 54.31 | 1.4729 | 2.264 [2.1909, 2.4692] | 2.226 | 6/6 |
| voice-design | vd_tech | F3 talker 步图 | 6 | 6 | 25.039 [24.456, 26.035] | 19.6 | 245 | 103.62 | 0.7724 | 1.154 [1.1456, 1.3445] | 1.181 | 6/6 |
| voice-design | vd_tech | F4 融合单图 | 6 | 6 | 9.536 [9.385, 9.7625] | 19.6 | 245 | 39.34 | 2.0337 | 3.152 [3.0229, 3.4061] | 3.101 | 6/6 |
| voice-design | vd_tech | F5 混合 | 6 | 6 | 9.515 [9.3775, 9.769] | 19.6 | 245 | 39.32 | 2.0347 | 3.154 [3.0234, 3.4106] | 3.107 | 6/6 |

## Cold capture cost (actual capture events, per process / bucket)

- base/sdpa_math/p0/base_short/hybrid: {"talker_step_cap512_official": 313.0}
- base/sdpa_math/p0/base_tech/full_graph: {"talker_step_cap1024_official": 322.8}
- base/sdpa_math/p0/base_tech/hybrid: {"talker_step_cap1024_official": 325.7}
- base/sdpa_math/p0/warmup/full_graph: {"talker_step_cap512_official": 381.6}
- base/sdpa_math/p0/warmup/hybrid: {"predictor_graph_ms": 232.8}
- base/sdpa_math/p0/warmup/pred_graph: {"predictor_graph_ms": 221.1}
- base/sdpa_math/p1/base_short/hybrid: {"talker_step_cap512_official": 278.7}
- base/sdpa_math/p1/base_tech/full_graph: {"talker_step_cap1024_official": 353.6}
- base/sdpa_math/p1/base_tech/hybrid: {"talker_step_cap1024_official": 332.7}
- base/sdpa_math/p1/warmup/full_graph: {"talker_step_cap512_official": 314.7}
- base/sdpa_math/p1/warmup/hybrid: {"predictor_graph_ms": 201.2}
- base/sdpa_math/p1/warmup/pred_graph: {"predictor_graph_ms": 212.9}
- voice-design/sdpa_math/long/vd_long/full_graph: {"talker_step_cap2048_official": 281.1, "talker_step_cap4096_official": 286.8}
- voice-design/sdpa_math/long/vd_long/hybrid: {"talker_step_cap1024_official": 342.7, "talker_step_cap2048_official": 281.1, "talker_step_cap4096_official": 286.7}
- voice-design/sdpa_math/long/warmup/full_graph: {"talker_step_cap1024_official": 336.7}
- voice-design/sdpa_math/long/warmup/hybrid: {"predictor_graph_ms": 204.2}
- voice-design/sdpa_math/p0/vd_short/hybrid: {"talker_step_cap512_official": 285.0}
- voice-design/sdpa_math/p0/warmup/full_graph: {"talker_step_cap512_official": 289.1}
- voice-design/sdpa_math/p0/warmup/hybrid: {"predictor_graph_ms": 210.9}
- voice-design/sdpa_math/p0/warmup/pred_graph: {"predictor_graph_ms": 226.1}
- voice-design/sdpa_math/p0/warmup/talker_graph: {"talker_step_cap512_official": 130.1}
- voice-design/sdpa_math/p1/vd_short/hybrid: {"talker_step_cap512_official": 286.0}
- voice-design/sdpa_math/p1/warmup/full_graph: {"talker_step_cap512_official": 295.2}
- voice-design/sdpa_math/p1/warmup/hybrid: {"predictor_graph_ms": 208.9}
- voice-design/sdpa_math/p1/warmup/pred_graph: {"predictor_graph_ms": 221.2}
- voice-design/sdpa_math/p1/warmup/talker_graph: {"talker_step_cap512_official": 126.7}
