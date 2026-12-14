#!/bin/bash
# capture_session_qtt.sh — one RDP-CLI capture of a Qwen3-TTS backend generation.
# usage: capture_session_qtt.sh <backend> <capture_id> <count> [delay_ms] [sqtt] [capture_mode] [auto_spec]
#   capture_mode: dispatch (default) | default (driver-chosen; use with auto_spec frame:N)
#   auto_spec: dispatch:1:COUNT (default) or e.g. frame:30
#   backend: official|static_eager|pred_graph|full_graph
#   count:   dispatches to capture (window size)
#   delay:   ms from CLI start when capture arms (confirmed semantics: CLI-start anchor)
# The harness schedules gen2 decode so the trigger lands near codec frame 30.
set -u
BACKEND="$1"; CAPID="$2"; COUNT="$3"; DELAY="${4:-240000}"; SQTT="${5:-maximum}"; CMODE="${6:-dispatch}"; AUTOSPEC="${7:-dispatch:1:$COUNT}"
SUITE="C:/Users/Rocm/Desktop/Qwen-TTS/rgp-suite-dl/extracted/RadeonDeveloperToolSuite-2026-10-02-1872"
R="C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm/research/QTT-GRAPH-1.1-RGP"
CAPS="$R/captures"; LOGS="$R/logs"
mkdir -p "$CAPS" "$LOGS"
REPO="C:/Users/Rocm/Desktop/Qwen-TTS/Qwen3-TTS-ROCm"

T_CLI=$(date +%s.%N)
T_ARM=$(python -c "print($T_CLI + $DELAY/1000.0)" 2>/dev/null || awk -v t="$T_CLI" -v d="$DELAY" 'BEGIN{printf "%.3f", t + d/1000.0}')
echo "=== session $CAPID backend=$BACKEND delay=${DELAY}ms count=$COUNT t_cli=$T_CLI t_arm=$T_ARM start $(date -Iseconds) ==="

"$SUITE/RadeonDeveloperPanelCLI.exe" --mode profiling \
  --process python \
  --rgp-capture-mode "$CMODE" \
  --rgp-auto-capture "$AUTOSPEC" \
  --rgp-render-op-count "$COUNT" \
  --rgp-auto-capture-delay "$DELAY" \
  --rgp-sqtt-buffer-size "$SQTT" \
  --verbose \
  -o "$CAPS/${CAPID}.rgp" > "$LOGS/${CAPID}_cli.log" 2>&1 &
CLI_PID=$!
sleep 3

cd "$REPO"
QWEN3_TTS_ROCM_MODELS_DIR="$REPO/models" PYTHONIOENCODING=utf-8 \
  ./.venv/Scripts/python.exe -I "$R/scripts/rgpqtt_backend.py" "$BACKEND" "$T_ARM" \
  "$R/logs/${CAPID}_record.json" > "$LOGS/${CAPID}_target.log" 2>&1 &
PY_PID=$!
echo "cli_pid=$CLI_PID python_pid=$PY_PID"

wait $PY_PID
PYEX=$?
echo "python_exit=$PYEX $(date -Iseconds)"

sleep 10
if [ -f "$CAPS/${CAPID}.rgp" ]; then
  stat -c "%s %y %n" "$CAPS/${CAPID}.rgp"
else
  echo "NO_RGP_YET waiting 30 more"
  sleep 30
  [ -f "$CAPS/${CAPID}.rgp" ] && stat -c "%s %y %n" "$CAPS/${CAPID}.rgp" || echo "NO_RGP_FINAL"
fi
if kill -0 $CLI_PID 2>/dev/null; then
  # kill the WINDOWS CLI process by image+start-time match, not the bash job PID
  # (git-bash PIDs are not Windows PIDs; Stop-Process on $CLI_PID misses the real process)
  powershell -NoProfile -Command "Get-Process RadeonDeveloperPanelCLI -ErrorAction SilentlyContinue | Where-Object { \$_.StartTime -gt (Get-Date).AddMinutes(-30) } | Stop-Process -Force -ErrorAction SilentlyContinue"
  echo "cli_stopped"
else
  echo "cli_already_exited"
fi
# verify no CLI survivor remains (a survivor holds the DevDriver router and breaks later sessions)
sleep 1
REMAIN=$(powershell -NoProfile -Command "(Get-Process RadeonDeveloperPanelCLI -ErrorAction SilentlyContinue | Measure-Object).Count")
echo "cli_survivors=$REMAIN"
echo "=== session $CAPID end $(date -Iseconds) ==="
