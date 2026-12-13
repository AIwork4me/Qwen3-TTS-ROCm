#!/usr/bin/env bash
# run_formal_11S.sh — QTT-GRAPH-1.1-S / QTS05 formal chain (sequential GPU, one process at a time).
# Steps: wait for GPU idle -> ablation vd -> ablation base -> formal q0..q4 (vd) -> q0..q4 (base)
#        -> strict L2 gate re-run. Every step is restartable: it is skipped iff its output file
#        already exists and is complete ("done": true / "written" marker). Exit code 15 from the
#        python steps is the hard_exit/TerminateProcess quirk on this platform — treated as OK.
cd "$(dirname "$0")/../../../" || exit 1
export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
PY=.venv/Scripts/python.exe
LOG=research/QTT-GRAPH-1.1-S/evidence
mkdir -p "$LOG"

# ---- wait for any earlier GPU script (rng_stream) to finish ----
for i in $(seq 1 120); do
  grep -q '^written ' "$LOG/qts02_rng_stream.log" 2>/dev/null && break
  sleep 15
done

run_step () {  # $1 output-json (done flag checked), $2 log, rest = command
  local out=$1 log=$2; shift 2
  if [ -f "$out" ] && grep -q '"done": true' "$out"; then
    echo "[chain] SKIP (done): $out"; return 0
  fi
  echo "[chain] RUN: $* -> $log"
  "$@" > "$log" 2>&1
  local code=$?
  if grep -q '^written ' "$log" || grep -q '"done": true' "$out" 2>/dev/null; then
    echo "[chain] OK ($code): $log"; return 0
  fi
  echo "[chain] FAILED ($code): $log (see tail)"; tail -5 "$log"; return 1
}

run_step research/QTT-GRAPH-1.1-S/evidence/qts01_ablation_voice-design.json "$LOG/abl_vd.log" \
  $PY -I research/QTT-GRAPH-1.1-S/scripts/bench_ablation.py --model voice-design
run_step research/QTT-GRAPH-1.1-S/evidence/qts01_ablation_base.json "$LOG/abl_base.log" \
  $PY -I research/QTT-GRAPH-1.1-S/scripts/bench_ablation.py --model base

for q in q0 q1 q2 q3 q4; do
  run_step "research/QTT-GRAPH-1.0/benchmark/h2h_voice-design_sdpa_math_$q.json" "$LOG/formal_vd_$q.log" \
    $PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model voice-design --attn sdpa_math \
    --backends official,full_graph --scenarios vd_short,vd_tech --reps 3 --tag "$q"
done
for q in q0 q1 q2 q3 q4; do
  run_step "research/QTT-GRAPH-1.0/benchmark/h2h_base_sdpa_math_$q.json" "$LOG/formal_base_$q.log" \
    $PY -I research/QTT-GRAPH-1.0/scripts/bench_h2h.py --model base --attn sdpa_math \
    --backends official,full_graph --scenarios base_short,base_tech --reps 3 --tag "$q"
done

run_step research/QTT-GRAPH-1.1-S/evidence/qts03_l2_gate.json "$LOG/qts03_l2_gate.log" \
  $PY -I research/QTT-GRAPH-1.1-S/scripts/verify_l2_gate.py

echo "[chain] ALL STEPS ATTEMPTED"
