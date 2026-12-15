# REPRODUCE.md — QTT-GRAPH-1.1-S

All commands run from the repository root (`C:\Users\Rocm\Desktop\Qwen-TTS\Qwen3-TTS-ROCm`)
in Git Bash with the mission venv. Every GPU script ends with `qtt.hard_exit` (this platform
hangs in interpreter teardown after HIP-graph work) and prints `written <evidence.json>` on
success — exit codes other than 0/15 with that marker are still successful runs.

```bash
export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"   # loader resolves models from cwd; never re-downloads
PY=.venv/Scripts/python.exe
```

## Environment requirements

Windows 11 · AMD Radeon RX 7900 XTX (gfx1100, 24 GB) · driver 32.0.32029.2010 · Python 3.12.16 ·
torch 2.12.0+rocm7.14.1 · HIP 7.14.60850 · transformers 4.57.3 · qwen-tts 0.1.1 · BF16.
Models in `models/`: `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (snapshot `1fb7c3d2a45e5da3`) and
`Qwen3-TTS-12Hz-1.7B-Base` (snapshot `45feed57dfb63675`) + tokenizer. The verified-platform
gate (`qtt.select`) refuses graph backends on any other fingerprint.

## Official baselines

```bash
# B1 (the runnable official baseline; B0 default fused SDPA fails on this platform — evidence r1/r2)
$PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn sdpa_math \
    --backends official --scenarios vd_short,vd_tech --reps 3 --tag <tag>
# B2 (transformers eager; auxiliary only)
$PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn eager \
    --backends official --scenarios vd_short,vd_tech --reps 3 --tag <tag>
```

## Graph backends (F2 predictor / F4 fused / F5 hybrid / F0+F1 controls)

```bash
$PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn sdpa_math \
    --backends pred_graph   --scenarios vd_short,vd_tech --reps 3 --tag <tag>    # F2
$PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn sdpa_math \
    --backends full_graph   --scenarios vd_short,vd_tech --reps 3 --tag <tag>    # F4
$PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn sdpa_math \
    --backends hybrid       --scenarios vd_short,vd_tech --reps 3 --tag <tag>    # F5
# F0/F1 ablation controls (lean loop; StaticCache+mask no graph) — one cold process per model:
$PY -I research/QTT-GRAPH-1.1-S/scripts/bench_ablation.py --model voice-design
$PY -I research/QTT-GRAPH-1.1-S/scripts/bench_ablation.py --model base
```

## Bit-exact comparisons

```bash
# Level 1: fixed-trajectory T1–T9 (predictor replica/graph 465 steps, talker step exact-length/
#          buckets/rollout, e2e sampled, microbench)  -> evidence/r3/verify_sdpa_math.json
$PY -I research/QTT-GRAPH-1.0/scripts/verify_graph.py
# Level 2/3: S1–S6 sampling/RNG, L1 growth==single, L2 strict fallback gate (QTS03-fixed verdict)
$PY -I research/QTT-GRAPH-1.0/scripts/verify_sampling.py
# Focused strict-L2 rerun (same scenario, current runtime)
$PY -I research/QTT-GRAPH-1.1-S/scripts/verify_l2_gate.py
# RNG stream continuity without reseeding (capture / fallback leave the stream intact)
$PY -I research/QTT-GRAPH-1.1-S/scripts/verify_rng_stream.py
# Capture-order matrix with replay-counter path proofs (S2/S3/S4)
$PY -I research/QTT-GRAPH-1.1-S/scripts/verify_capture_order.py
```

## Capacity boundary

```bash
$PY -I research/QTT-GRAPH-1.1-S/scripts/verify_capacity_boundary.py   # C1 256-limit, C2 cap2048 probe, C3 over-limit
$PY -I research/QTT-GRAPH-1.1-S/scripts/verify_f2_long.py            # F2 on long text (separate claim)
```

## Formal benchmark (QTS05, preregistered)

```bash
bash research/QTT-GRAPH-1.1-S/scripts/run_formal_11S.sh   # 5 cold processes per model, B1+F4, 3 seeds, natural EOS
bash research/QTT-GRAPH-1.1-S/scripts/run_probes_11S.sh   # waits for the chain, then boundary/F2/nodes probes
```

## Statistics

```bash
$PY -I research/QTT-GRAPH-1.1-S/scripts/summarize_formal_11S.py   # prereg analysis of the q0–q4 matrix
$PY -I research/QTT-GRAPH-1.0/scripts/summarize_h2h.py            # repaired paired summarizer (all h2h files)
# historical v2 conventions: research/QTT-GRAPH-1.1/recompute_stats.py (121-record gated dataset)
```

## Publishing (git transport blocked on this network)

```bash
$PY -I research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py --dry-run
QTT_PUSH_CONFIRM=yes $PY -I research/QTT-GRAPH-1.1-S/scripts/push_via_api_11S.py \
    --pr research/QTT-GRAPH-1.1-S/PR_BODY.md    # Draft PR; main never merged automatically
```

## Known limitations

B0 (default fused SDPA) cannot run on this platform; vd_long (kv>2048) graph paths are
non-bit-exact (Tier B, rejected from the claim); GQA attention rejected; greedy/beam/batch>1
fall back to official; single-process multi-runtime stacking refused (OPEN-1 guard); ~3× claims
are versus B1 (SDPA MATH) only.
