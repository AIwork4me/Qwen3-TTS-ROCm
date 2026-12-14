#!/bin/bash
# capture_session.sh — one RDP-CLI capture session against a fresh probe run.
# usage: capture_session.sh <mode: eager|graph> <delay_ms> <count> <capture_id>
# CLI must be started BEFORE the python target (mission RGP01 requirement).
set -u
MODE="$1"; DELAY="$2"; COUNT="$3"; CAPID="$4"
SUITE="C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872"
RESEARCH="C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.1-RGP"
CAPS="$RESEARCH/captures"; LOGS="$RESEARCH/logs"
mkdir -p "$CAPS" "$LOGS"
REPO="C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm"

echo "=== session $CAPID mode=$MODE delay=${DELAY}ms count=$COUNT start $(date -Iseconds) ==="

# 1. start RDP CLI first (headless auto-capture), log verbosely
"$SUITE/RadeonDeveloperPanelCLI.exe" --mode profiling \
  --process python \
  --rgp-capture-mode dispatch \
  --rgp-auto-capture "dispatch:1:$COUNT" \
  --rgp-render-op-count "$COUNT" \
  --rgp-auto-capture-delay "$DELAY" \
  --rgp-sqtt-buffer-size high \
  --verbose \
  -o "$CAPS/${CAPID}.rgp" > "$LOGS/${CAPID}_cli.log" 2>&1 &
CLI_PID=$!
echo "cli_pid=$CLI_PID"
sleep 3

# 2. run the probe target
cd "$REPO"
QWEN3_TTS_ROCM_MODELS_DIR="$REPO/models" PYTHONIOENCODING=utf-8 \
  ./.venv/Scripts/python.exe -I "$RESEARCH/scripts/rgp_probe.py" "$MODE" \
  > "$LOGS/${CAPID}_target.log" 2>&1 &
PY_PID=$!
echo "python_pid=$PY_PID"

# 3. wait for probe to finish (probe has 30+20+15 s of internal timing + setup)
wait $PY_PID
echo "python_exit=$?  $(date -Iseconds)"

# 4. give the CLI time to flush the capture, then inspect
sleep 8
ls -la "$CAPS/${CAPID}.rgp" 2>/dev/null || echo "NO_RGP_YET"

# 5. stop the CLI if still alive (kill only the exact PID we launched)
if kill -0 $CLI_PID 2>/dev/null; then
  powershell -NoProfile -Command "Stop-Process -Id $CLI_PID -Force -ErrorAction SilentlyContinue"
  echo "cli_stopped"
else
  echo "cli_already_exited"
fi
echo "=== session $CAPID end $(date -Iseconds) ==="
