# RNG_CACHE_FALLBACK_CORRECTNESS.md — QTS03 delivery (QTT-GRAPH-1.1-S)

Scope: RNG semantics, cache-state safety and exact-fallback correctness of the graph runtime,
i.e. mission §6 (QTS03). Every claim below points at raw evidence; negative/uncertain items are
kept as such.

## 1. The mid-loop fallback RNG defect — mechanism and fix

**Defect (pre-QGC08)**: `_generate` caught `UnsupportedGraph` after graph replays had already
consumed philox offsets and simply re-ran the official `generate`. The re-run therefore sampled
from an advanced RNG state → different (valid but non-reproducible) audio. This is exactly what
the r5 L2 record shows (`output_equals_official: false`, 184 ≠ official frames) — and the old
L2 verdict hid it (see §4).

**Fix** (`qtt/core.py::_generate`, adopted in commit 31cbd9c): the CUDA RNG state is snapshotted
**before** the graph loop starts (`torch.cuda.get_rng_state(dev)`), and restored verbatim before
the whole-request official re-run (`torch.cuda.set_rng_state`). The re-run therefore reproduces
the clean official generation of that seed bit-for-bit. Counter `stats["fallback_rng_restored"]`
records each restoration. Request-level model state is safe by construction: a failed request's
KV lives in runtime-internal StaticCache buckets (rewritten from the official cache at `begin()`),
never in the model's own state; the official re-run rebuilds everything from inputs.

**Semantic rule**: the fallback never reseeds and never substitutes a constant seed — it restores
the exact stream the request started with (mission §6.2-A/B). Paths that cannot prove restoration
safety are refused instead ( UnsupportedGraph → official), never silently non-exact.

## 2. Verified fallback scenarios (all bit-exact vs clean official, same seed)

| Scenario | Evidence | Result |
|---|---|---|
| Upfront over-capacity (RNG not yet consumed by graph) | `research/QTT-GRAPH-1.1/evidence/qgc07_qgc08.json` B2 | equal ✓ (rng_restored=1) |
| Mid-loop growth → next bucket exceeds `exact_max_cap` (graph already consumed RNG) | same file B1 (`graph_frames_before_fallback=116`-style, l0=367 cap512→1024>512) | equal ✓ (rng_restored=1) |
| Buckets 512 / 1024 e2e after the fix | same file B3 | equal ✓ both buckets |
| Strict-gate re-run of the L2 scenario (cap-384, 300-frame request) | `research/QTT-GRAPH-1.1-S/evidence/qts03_l2_gate.json` | see CORRECTIONS.md §1 + this file §4 |
| Capacity-256 qualified limit (no real prompt fits) → upfront fallback | `qts04_capacity_boundary.json` C1 | (QTS04 cell, same mechanism) |
| Over-limit (needs 2048 > exact_max_cap 1024) → upfront fallback | `qts04_capacity_boundary.json` C3 | (QTS04 cell, same mechanism) |

**Fallback after-effects on the NEXT request (no reseed)** — `qts02_rng_stream.json` T3:
seed 7002 → graph request that falls back mid-loop (bit-exact vs control c1) → following
**official** generation without reseed equals the clean two-official-generation continuation
(f2 == c2 bit-exact). The fallback leaves no RNG residue. T2 proves the same for pure
capture+replay (no fallback): the stream after a graph request is exactly the eager stream.

## 3. Consecutive requests / state isolation (Level-3)

* 100-request stability suite (`research/QTT-GRAPH-1.1/evidence/qgc09_stability.json`):
  interleaved scenarios, seeds, voice descriptions, sampling-parameter variants, greedy,
  A→B→A switching, mid-length growth; repeated (seed,text,desc) requests reproduce previous
  codes hashes (repeat_matches_previous all true); fallback list empty on the served path;
  peak VRAM stable ~4.3–4.5 GB allocated.
* Same-graph multi-replay: every multi-frame generation replays one graph hundreds of times
  (e.g. 549 replays in `qts03_capture_order.json` S4) — bit-exact throughout.
* Fresh vs reused runtime: capture-order sequences S1–S4 build fresh runtimes per phase and stay
  bit-exact; hybrid single-runtime mode switching covered by QGC08 A2-seq2 (3 switches exact).

## 4. OPEN-1 capture order — bounded closure with counter proofs

Historical finding (r3 `twograph_diag.json`): non-exact draws appeared with **stacked runtimes**
(variant Y: predictor-graph wrapper + second runtime capturing further step graphs); not with
lazy predictor capture after step graphs (X) nor same-process pred replay (Z).

This mission's real-path matrix (`qts03_capture_order.json`, voice-design, refs captured before
any graph work in-process):

| Sequence | Bit-exact vs official | Path proof (per-request counters) |
|---|---|---|
| S1 Predictor → Full Graph (adopted QGC08 seq1) | ✓ / ✓ | QGC08 evidence |
| S2 Full Graph → Predictor | ✓ ✓ | replays 217/217, graph_frames 217/217 |
| S3 Predictor → Full → Predictor | ✓ ✓ ✓ | replays 217 / 217 / 217 |
| S4 Full(512) → Predictor → Full(**new bucket 1024**) | ✓ ✓ ✓ | replays 217/217/**549**, S4 new bucket captured `talker_step_cap1024_official` |

Structural guard (adopted 31cbd9c): `install()` refuses a second runtime on one model instance
(`UnsupportedGraph`) — the stacked configuration that reproduced the deviation is unreachable in
any supported path; `remove()` → new runtime is the supported rebuild path (S2–S4 use it).
Root cause remains open (suspected philox/graph-pool interaction during capture) — recorded, not
claimed solved; all production-reachable orders verified exact; unsafe stacking excluded by design.

## 5. OPEN-2 GQA attention — REJECTED / unreachable (no research this round)

Per mission §6.4: not developed, not optimized, not listened to. Mechanically verified:
`GraphRuntime(..., step_attention="gqa")` → refused (`allow_gqa=False` default);
`qtt.select` production entry never passes `step_attention`; `select.DISABLED` lists GQA;
explicit `rocm_graph`/`hybrid_graph` additionally pass the verified-platform gate (QGC12).
Known K/V-residual dependency recorded (`evidence/r3/state_diag.json` X1). GQA never enters F4
statistics or any Tier S claim.

## 6. Graph capture and the RNG stream (mission L3 "capture 是否扰动后续随机流")

`capture_graph` wraps capture in `torch.random.fork_rng` — in-graph multinomial during warmup/
capture cannot advance the eager stream. Verified end-to-end by `qts02_rng_stream.json` T2
(capture in-loop, then official continuation equal to the clean two-official stream) — i.e. the
suite's per-request reseeding never masked pollution; the no-reseed stream itself is intact.

## 7. GPU-context caveat

If a graph execution ever fails with a corrupted GPU context, the runtime does not continue on a
possibly-polluted context (fallback triggers only on `UnsupportedGraph`, a clean host-side
refusal; a HIP error propagates and fails the request loudly). No such corruption occurred in
any evidence of this mission.
