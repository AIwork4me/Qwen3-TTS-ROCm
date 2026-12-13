#!/usr/bin/env bash
# run_probes_11S.sh — post-chain GPU probes (sequential): capacity boundary, F2-long, graph nodes.
# Waits for the formal chain to finish (chain_11S.log ends with ALL STEPS ATTEMPTED).
cd "$(dirname "$0")/../../../" || exit 1
export QWEN3_TTS_ROCM_MODELS_DIR="$PWD/models"
PY=.venv/Scripts/python.exe
LOG=research/QTT-GRAPH-1.1-S/evidence

for i in $(seq 1 400); do
  grep -q 'ALL STEPS ATTEMPTED' "$LOG/chain_11S.log" 2>/dev/null && break
  sleep 30
done

for probe in verify_capacity_boundary verify_f2_long probe_graph_nodes; do
  out="$LOG/$([ $probe = verify_capacity_boundary ] && echo qts04_capacity_boundary.json || { [ $probe = verify_f2_long ] && echo qts04_f2_long.json || echo qts06_graph_nodes.json; })"
  if grep -q '^written ' "$LOG/${probe}.log" 2>/dev/null; then
    echo "[probes] SKIP: $probe"; continue
  fi
  echo "[probes] RUN: $probe"
  $PY -I "research/QTT-GRAPH-1.1-S/scripts/$probe.py" > "$LOG/${probe}.log" 2>&1
  code=$?
  grep -E 'VERDICT|written|error' "$LOG/${probe}.log" | tail -3
  echo "[probes] exit=$code"
done
echo "[probes] DONE"
