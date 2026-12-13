#!/usr/bin/env bash
# run_formal_chain.sh — QTT-GRAPH-1.0 / R8 formal head-to-head on Windows gfx1100.
#
# Every line is ONE PROCESS (model loaded once, backends interleaved inside the process:
# rep -> scenario -> backend). p0 / p1 are independent processes. Official baselines also run
# in their own processes: B1 alone (clean VRAM) and B2 with transformers eager attention.
# Nothing runs concurrently: one GPU, sequential.
#
# Usage (from anywhere):  bash research/QTT-GRAPH-1.0/scripts/run_formal_chain.sh
# Runtime on the reference machine: ~55 minutes.
set -u
cd "$(dirname "$0")/../../.." || exit 1
export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
PY=.venv/Scripts/python.exe
S=research/QTT-GRAPH-1.0/scripts
E=research/QTT-GRAPH-1.0/evidence

run() {  # run <name> <bench_h2h args...>
  local name=$1; shift
  echo "=== $name start $(date +%T)"
  "$PY" "$S/bench_h2h.py" "$@" > "$E/r8_$name.log" 2>&1
  echo "exit=$? $(date +%T)" >> "$E/r8_$name.log"
  echo "=== $name exit $(tail -1 "$E/r8_$name.log")"
}

VD=official,lean_eager,pred_graph,talker_graph,full_graph,hybrid
run vd_p0    --model voice-design --backends "$VD" --scenarios vd_short,vd_tech --reps 3 --tag p0
run vd_p1    --model voice-design --backends "$VD" --scenarios vd_short,vd_tech --reps 3 --tag p1 --no-reference
run vd_long  --model voice-design --backends official,full_graph,hybrid --scenarios vd_long --reps 1 \
             --max-new-tokens 4096 --tag long --no-reference
run vd_solo  --model voice-design --backends official --scenarios vd_short,vd_tech --reps 2 --tag solo --no-reference
run vd_eager --model voice-design --attn eager --backends official --scenarios vd_short,vd_tech --reps 3 --tag p0 --no-reference

BASE=official,pred_graph,full_graph,hybrid
run base_p0    --model base --backends "$BASE" --scenarios base_short,base_tech --reps 2 --tag p0
run base_p1    --model base --backends "$BASE" --scenarios base_short,base_tech --reps 2 --tag p1
run base_eager --model base --attn eager --backends official --scenarios base_short,base_tech --reps 2 --tag p0

echo "=== close_qg02 $(date +%T)"
"$PY" "$S/close_qg02.py" > "$E/r1_close_qg02.log" 2>&1; echo "exit=$?" >> "$E/r1_close_qg02.log"
"$PY" "$S/summarize_h2h.py"  > "$E/r8_summary.log" 2>&1
"$PY" "$S/quality_metrics.py" > "$E/r7_quality.log" 2>&1
"$PY" "$S/make_ab_page.py"   > "$E/r7_ab_page.log" 2>&1
echo "=== chain done $(date +%T)"
