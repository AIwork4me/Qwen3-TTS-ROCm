# QTT-GRAPH-1.0 — Quality-preserving HIP-graph acceleration for Qwen3-TTS on Windows Native ROCm (gfx1100)

**Draft — not for merge.** All results are measured on one machine (Windows 11, RX 7900 XTX / gfx1100, torch 2.12.0+rocm7.14.1, transformers 4.57.3, qwen-tts 0.1.1, bf16) and are not claims about other GPUs (gfx1151 re-verification guide included in `research/QTT-GRAPH-1.0/DELIVERABLES_R1.md`).

## What this adds

A pure-Python research runtime (`research/QTT-GRAPH-1.0/qtt/`) that accelerates Qwen3-TTS 1.7B decode with HIP Graphs **without touching the installed libraries, the model weights, the precision or the sampling configuration**:

- `PredictorRunner` — the official 15-step code-predictor loop (official HF `_sample` sequence, official modules, official DynamicCache) captured into one graph.
- `TalkerStepRunner` — one official talker decode step on a transformers `StaticCache` with a device-built 4D additive mask (works around `masking_utils.eager_mask`, which cannot be captured; no layer unrolling).
- `GraphRuntime` — per-instance takeover of the official `generate()` (lean `_sample` loop), backends `lean_eager` / `pred_graph` / `talker_graph` / `full_graph` / `hybrid`, bucketed caches with growth, and explicit `UnsupportedGraph` fallback to the untouched official path.
- `qtt.select.graph_backend(tts, "auto")` — product-facing selector; `auto` enables a graph backend only on the verified platform fingerprint and keeps a list of not-qualified configs disabled.

## Verified quality

On the real VoiceDesign/Base models, same seed, end to end: **codec tokens AND PCM bit-identical to the untouched official path** for `pred_graph`, `talker_graph`, `full_graph` and `hybrid` (teacher-forced logits 465/465 steps bit-exact; deterministic across fresh/reused runtimes; sampling/RNG closure and bucket-growth equality verified — see `evidence/r3/`, `evidence/r5/`). Non-exact options (GQA-broadcast attention) are documented as **not qualified** and disabled by default. No ASR/speaker-similarity evaluators were installed; human A/B blind listening is pending (`artifacts/QTT-GRAPH-1.0/listening/ab.html` is generated locally, not committed).

## Platform findings (Windows gfx1100)

- The fused SDPA backends (flash, mem-efficient) fail **already in plain eager mode** (0/45 cases each) → the stock `attn_implementation="sdpa"` configuration cannot run the official model; MATH works everywhere including inside graphs.
- No kernel-fusion path exists in this environment (no Triton, no GPU compiler) → all speedup must come from replaying the official kernels; the bottleneck is per-kernel dispatch (~7700 tiny kernels per codec frame, ~5 µs each eager).
- After HIP-graph work the process can hang for minutes in DLL teardown; the runtime uses `TerminateProcess`-style exit.
- Full compatibility matrix, failure root causes (including which historical "platform failures" were actually test-harness bugs), install/rollback and the gfx1151 re-verification guide: `research/QTT-GRAPH-1.0/DELIVERABLES_R1.md`. Final report with all measurements: `research/QTT-GRAPH-1.0/REPORT_R1.md`.

## Reproducing

```
python research/QTT-GRAPH-1.0/scripts/verify_graph.py --attn sdpa_math     # T1–T9 bit-exactness
python research/QTT-GRAPH-1.0/scripts/diag_frames.py                       # every backend vs official, per frame
python research/QTT-GRAPH-1.0/scripts/verify_sampling.py                   # sampling/RNG + bucket growth/limits
bash  research/QTT-GRAPH-1.0/scripts/run_formal_chain.sh                   # formal head-to-head with real audio
```

Everything is append-only evidence (`evidence/`) plus an experiment ledger (`EXPERIMENT_LEDGER.jsonl`). Nothing modifies `site-packages`; rollback is "stop importing the package".
