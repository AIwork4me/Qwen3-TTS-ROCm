# EXACT_CAPACITY_BOUNDARY.md — QTS04 (QTT-GRAPH-1.1-S)

The four quantities the mission forbids conflating:

* **cache capacity bucket** — the StaticCache capacity of a captured step graph (256…8192 ladder);
* **effective KV length** — prompt KV (`l0`) + frames decoded so far (what attention actually sees);
* **configured max tokens** — `max_new_tokens` (official default 2048; frames = max_length − 1);
* **actual generated frames** — what the request really produced (natural EOS usually ≪ cap).

`exact_max_cap` (default **2048**) bounds the capacity of graphs allowed to use the official
exact attention; a request needing a larger bucket raises `UnsupportedGraph` → whole-request
official re-run with RNG restored (bit-exact; see RNG_CACHE_FALLBACK_CORRECTNESS.md).

## 1. Boundary matrix (fresh cells this mission + historical cells)

| Cell | Capacity bucket | Effective KV observed | Attention path | Result | Evidence |
|---|---|---|---|---|---|
| C1 | qualified limit 256 (smallest fitting bucket 512 > 256) | l0≈264 (vd_short) | — (refused) | upfront fallback, **bit-exact** (codes+PCM, rng_restored=1) | `qts04_capacity_boundary.json` C1 |
| e2e 512 | 512 | l0≈264–268 + ≤~240 frames | official exact, in-graph | bit-exact | QGC08 B3 cap512; r5 S1–S6; formal matrix q0–q4 (60/60) |
| e2e 1024 | 1024 | l0≈367 + ≤~650 frames | official exact | bit-exact | QGC08 B3 cap1024; r5 L1 partner runs |
| growth ladder | 512→640→768→1024 | l0=367 + 511 frames → kv 878 | official exact | growth == single-bucket == official, bit-exact (fixed-length; official 62.198 s vs growth 21.345 s vs single 20.702 s) | r5 `verify_sampling.json` L1 |
| **C2** | **2048** | **l0=853 + 1099 frames → kv 1952** | official exact (`cap2048: official`) | **bit-exact e2e sampled fixed-length** (1099/1099 frames, no divergence; official 131.30 s → graph 55.08 s = 2.38×; 1099 replays, 0 grows) | `qts04_capacity_boundary.json` C2 |
| C3 | needs 2048 > exact_max_cap 1024 | l0≈853 + ≤1099 | — (refused) | upfront fallback, **bit-exact** (rng_restored=1) | `qts04_capacity_boundary.json` C3 |
| fixed-trajectory buckets | 512 / 1024 / 2048 | teacher-forced steps | official exact | 4/4 steps bit-exact each cap (GQA 0/4 — rejected) | r3 T6 |
| long prompt (Voice Description) | 512 | instruct 1267 / 4000 chars, served | official exact | bit-exact, no truncation | QGC08 B4 |
| **F2 long text (mission §7.4)** | — (talker keeps official DynamicCache) | l0≈853 + 2470 frames → kv≈3320 | talker official eager | **bit-exact at natural EOS** (2470/2470 frames, codes+PCM; official 304.80 s → F2 148.91 s = **2.047×**) — the exact long-form option, reported separately from F4 | `qts04_f2_long.json` |
| long output F4, natural EOS, kv>2048 | beyond 2048 | l0≈853 + ~2470 frames → kv≈3300–3800 | MATH SDPA wide-kv | **non bit-exact** (2470 vs 2476 frames; ULP reduction-order accumulation) → `REJECTED_FROM_BIT_EXACT_CLAIM`, Tier B | r8 vd_long records; R1 report |

## 2. The frozen verified range

* **End-to-end sampled, natural EOS, bit-exact**: effective KV ≤ ~900 (all four formal scenarios:
  vd_short/tech l0≈264–367 + ≤650 frames; base adds ≈217 reference-prompt frames to l0), buckets
  512/1024, both models. The formal matrix (QTS05) re-proves this 5×3×4 with cross-process hash
  identity (60/60 F4 records bit-exact).
* **Fixed-length e2e probe extends the exact region to kv 1952** (C2, cap-2048 bucket, 1099/1099
  frames, no divergence) — the largest directly observed bit-exact KV. The exact/非exact boundary
  for F4 therefore lies between kv 1952 (exact) and kv≈3300 (vd_long divergence); where exactly
  in between is NOT pinned down and no claim is made inside that gap.
* **Long-form exact option = F2** (predictor graph + official DynamicCache talker): bit-exact at
  natural EOS out to kv≈3320 (2470/2470 frames), 2.047× — separate claim, never mixed with F4's.
* **Beyond 2048 for F4**: exact-attention graphs are not constructed (explicit limit); the only
  attempted wide-kv F4 runs diverge → excluded from any bit-exact claim. `exact_max_cap=2048`
  remains a *safety limit*; with C2 it is now also *probe-backed up to kv 1952*.
* **Capacity 256**: no real workload fits (minimum prompt l0≈264 > 256); a 256-qualified graph
  can never serve a real request — documented rather than "supported".

## 3. Safe-configuration freeze (mission §7.3)

Verified identity for Tier S claims: the frozen platform fingerprint (QTS00), model snapshots
`1fb7c3d2…` / `45feed57…`, F01 assets V1.8.0 dictionary + V4.0 description (or the
ENGINEERING_TEST_ONLY ICL reference), checkpoint-default sampling (`sampling_config_hash
96bfa050…`), `max_new_tokens=2048`, batch 1, `step_attention="auto"` → official exact attention
only. Any of `step_attention="gqa"`, explicit unverified platforms, custom buckets exceeding the
ladder, or user overrides of `exact_max_cap` above 2048 leave the verified envelope (gqa is
refused outright; platform gating refuses unverified stacks). If deviations were ever observed
inside the range, the range shrinks — the gate never loosens.
