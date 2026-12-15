# CORRECTIONS.md — QTT-GRAPH-1.1-S historical corrections (no original evidence deleted)

## 1. evidence/r5/verify_sampling.json — L2 FALSE PASS (QTS03 §6.1)

**Original record** (kept verbatim at `research/QTT-GRAPH-1.0/evidence/r5/verify_sampling.json`,
`tests.L2_capacity_limit_fallback`):

```json
"fallback_reasons": ["cache capacity 512 exceeds the exact-attention graph limit 384"],
"output_equals_official": false,
"grows_before_fallback": 0,
"graph_frames_before_fallback": 116,
"frames": 184, "complete": true
```

with `verdicts.L2 = true`.

**Why it was a false PASS**: the old verdict expression in `scripts/verify_sampling.py` was
`"L2": len(rt_l.stats["fallbacks"]) > 0 and rL2["complete"]` — it required only that a
fallback occurred and that the audio completed. `output_equals_official` was recorded but
never consulted; it was **false** (the pre-QGC08 runtime re-ran the official path after the
graph had already consumed RNG, producing a different draw: 184 frames ≠ official).

**Corrections applied**:
1. `scripts/verify_sampling.py` L2 verdict now REQUIRES: fallback occurred AND every
   fallback reason matches the capacity-limit pattern AND codes bit-exact AND PCM bit-exact
   AND frames equal AND eos_in_codes equal AND both runs complete (natural EOS). New fields
   `pcm_equals_official`, `frames_equal_official`, `eos_in_codes_equal`, `rng_restored`
   recorded.
2. The runtime itself was fixed earlier in QGC08 (`qtt/core.py` `_generate`: the philox RNG
   state is snapshotted before the graph loop and restored before the official re-run),
   making mid-loop fallbacks bit-exact vs the clean official run of the same seed
   (`research/QTT-GRAPH-1.1/evidence/qgc07_qgc08.json` B1/B2).
3. Focused re-run of the same L2 scenario under the strict gate (current runtime):
   `research/QTT-GRAPH-1.1-S/evidence/qts03_l2_gate.json`.

**Standing rule**: any L2-style PASS without codes+PCM equality is invalid; fallback +
completeness alone never demonstrates bit-exactness.

## 2. Prior corrections adopted from QTT-GRAPH-1.1 (QGC02)

See `reports/QTT-GRAPH-1.1/SCIENTIFIC_CORRECTION_REPORT.md` (B1/B2 labeling, 3.20×/3.26×
adjudication, capture-cost generalisation, generated-frame denominator, paired statistics,
single-sample CI suppression). Those corrections remain in force; the present mission's
statistics build on the same conventions.
