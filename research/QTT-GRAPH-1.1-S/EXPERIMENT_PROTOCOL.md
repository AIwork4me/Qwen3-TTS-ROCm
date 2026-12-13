# EXPERIMENT_PROTOCOL.md — QTT-GRAPH-1.1-S

Mission: **bit-exact ~3× acceleration of official PyTorch-native Qwen3-TTS inference on
Windows ROCm (RX 7900 XTX, gfx1100)**, holding model weights, BF16, official PyTorch ops and
sampling semantics fixed; the only mechanism under study is HIP Graph capture/replay of the
official computation. Frozen before the confirmation runs; nothing here may be altered by
results.

## 0. Environment (QTS00, verified 2026-12-13)

Windows 11 (26300) · AMD Radeon RX 7900 XTX (gfx1100, 23.98 GB, 48 CUs) · driver 32.0.32029.2010 ·
Python 3.12.16 · torch 2.12.0+rocm7.14.1 · HIP 7.14.60850 · transformers 4.57.3 · qwen-tts 0.1.1 ·
BF16. Identical to the frozen R1 fingerprint → all R1/QGC historical evidence admissible.
Models: Qwen3-TTS-12Hz-1.7B-VoiceDesign (local snapshot 1fb7c3d2a45e5da3) and
Qwen3-TTS-12Hz-1.7B-Base ICL (local snapshot 45feed57dfb63675), local `models/` (gitignored,
no re-download).

## 1. Backends under study (mission §1 matrix)

| ID | Backend | Mechanism |
|---|---|---|
| B1 | official sdpa+MATH (`attn_implementation` default, fused SDPA backends disabled at runtime) | the runnable official baseline |
| B0 | official default sdpa | **platform failure** (flash/mem-efficient SDPA crash in eager; evidence r1/r2) — never a comparison target |
| B2 | official transformers eager | auxiliary reference only, never replaces B1 in speedup claims |
| F0 | `lean_eager` | official modules, simplified loop, no graph |
| F1 | `static_eager` (NEW this mission) | the exact F4 computation (StaticCache + device-built 4D mask + fused predictor per frame) executed eagerly — NO capture/replay |
| F2 | `pred_graph` | predictor 15-step graph, talker official eager |
| F3 | `talker_graph` | talker step graph (official exact attention), predictor official nested generate |
| F4 | `full_graph` | predictor + talker step fused into ONE graph, one replay per frame |
| F5 | `hybrid` | per-request F2/F4 decision |

## 2. Bit-exactness gate (QTS02, unchanged from mission §5)

PASS ⇔ codec tokens bit-equal AND native PCM bit-equal AND sample rate equal AND sample count
equal AND equivalent completion semantics (natural EOS), for identical model+revision+BF16+
text+description/reference+seed+sampling+official attention path. Anything else = `NOT_BIT_EXACT`.
Native arrays compared before any float32/int16 conversion; WAV container hash recorded
separately (container metadata ≠ PCM). No listening test, no MOS/CER/WER/similarity — those
cannot upgrade a non-exact result.

## 3. Formal confirmation experiment (QTS05)

Preregistration: `configs/prereg_formal_11S.json` (SHA256 frozen in the ledger BEFORE any run).
5 cold processes per model (tags q0–q4) × {B1, F4} × 3 preregistered seeds per scenario ×
4 scenarios (vd_short 101–103, vd_tech 102–104, base_short 201–203, base_tech 202–204) →
15 pairs per scenario, natural EOS, 48-frame seed-777 warmup per backend (captures land there;
formal records warm). Interleaved order rep→scenario→backend inside each process; sequential
processes. Timing = untouched official API wall clock (observer only on `speech_tokenizer.decode`).
ICL reference encoded once per process for BOTH backends (`icl_ref_encode_s` recorded).
Statistics: per-scenario paired median + percentile bootstrap CI95 (4000, seed 0) over pairs +
process-cluster bootstrap (4000, seed 1); primary = geomean(vd_short, vd_tech) ≥ 3.00×;
"statistically proven ≥3×" only if both vd CI95 lower bounds ≥ 3. Single samples: CI = N/A.

## 4. Ablation (QTS01)

One cold process per model; backends per §1; 2 seeds × 2 scenarios per model; same warmup,
interleaving and observer as §3; F0/F2/F3/F5 may additionally cite the gated historical
121-record formal dataset (`reports/QTT-GRAPH-1.1/FORMAL_DATASET_MANIFEST.json`) — F1 is new
and measured fresh. Attribution split: (i) loop simplification = B1→F0; (ii) StaticCache +
device mask = F0→F1; (iii) pure graph capture/replay = F1→F4 (identical computation, only the
execution mechanism differs); predictor-graph-only = F2; talker-only = F3; scheduling policy = F5.

## 5. Correctness & boundary experiments

* QTS03 capture-order matrix (`scripts/verify_capture_order.py`): S2 Full→Pred, S3 Pred→Full→Pred,
  S4 Full(512)→Pred→Full(1024 new bucket); every request proven by replay/graph/lean-frame
  counters + bit-exactness vs clean official refs. S1 adopted from QGC08 A2-seq1.
* QTS02 L3 RNG stream (`scripts/verify_rng_stream.py`): no-reseed continuation before/after graph
  capture and before/after a mid-loop RNG-restored fallback.
* QTS03 L2 strict gate (`scripts/verify_l2_gate.py` + fixed `verify_sampling.py`): fallback +
  accurate reason + codes + PCM + frames + EOS + completeness. Historical r5 false PASS
  corrected in `CORRECTIONS.md` (original evidence untouched).
* QTS04 boundary (`scripts/verify_capacity_boundary.py`): C1 qualified-limit 256 (no real prompt
  fits → upfront fallback), C2 cap-2048 fixed-length probe (kv→~1960), C3 over-limit fallback;
  historical cells: 512/1024 e2e, growth==single (kv≈878), bucket ladder T6/T7, long Voice
  Description (999/4000 ch), vd_long natural-EOS beyond 2048 (Tier B, non-exact, rejected).

## 6. Governance

Append-only ledger (`EXPERIMENT_LEDGER.jsonl`); raw evidence never edited; negative results
archived; formal statistics only from manifest-admitted FORMAL_BENCHMARK records; publication
via GitHub REST API (git transport blocked) as a **Draft PR** from
`research/qtt-graph-1.1-bit-exact-native-pytorch`; main never auto-merged.
