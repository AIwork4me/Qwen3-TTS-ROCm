#!/usr/bin/env bash
# gfx1151_qualify.sh — QTT-GRAPH-1.1 / QGC11: one-command qualification entry for a
# REAL Radeon 8060S (gfx1151) machine. Run from the repository root of Qwen3-TTS-ROCm
# with models already placed under models/ (see README). Every step logs to
# research/QTT-GRAPH-1.1/evidence/gfx1151/ and the chain STOPS at the first failure:
# do not weaken any gate to make it pass.
#
# Prereqs: .venv with the R1-pinned stack FOR THIS MACHINE recorded first:
#   .venv/Scripts/python.exe -c "import torch,transformers;print(torch.__version__,torch.version.hip,transformers.__version__)"
set -euo pipefail
PY=.venv/Scripts/python.exe
E=research/QTT-GRAPH-1.1/evidence/gfx1151
mkdir -p "$E"

echo "[0] platform fingerprint + auto selection (expected: verified_platform=False -> official)"
$PY -c "import sys; sys.path.insert(0,'runtime'); from qtt_runtime import platform_info, verification; import json; print(json.dumps(verification(platform_info()), indent=1))" | tee "$E/00_fingerprint.json"

echo "[1] SDPA platform characterization (math/flash/mem-efficient/eager)"
$PY research/QTT-GRAPH-1.0/scripts/diag_sdpa.py > "$E/01_diag_sdpa.log" 2>&1 || { echo "FAIL step1"; exit 1; }

echo "[2] graph runtime capability T1-T9 (must be all OK; --step-attention official = production path)"
$PY research/QTT-GRAPH-1.0/scripts/verify_graph.py --attn sdpa_math --step-attention official > "$E/02_verify_graph.log" 2>&1 || { echo "FAIL step2"; exit 1; }

echo "[3] five backends end-to-end bit-exactness vs official"
$PY research/QTT-GRAPH-1.0/scripts/diag_frames.py > "$E/03_diag_frames.log" 2>&1 || { echo "FAIL step3"; exit 1; }
$PY -c "import json;d=json.load(open('research/QTT-GRAPH-1.0/evidence/r3/frames_diag.json'));assert all(v['equal_official'] for k,v in d.items() if isinstance(v,dict) and 'equal_official' in v);print('frames diag OK')" || exit 1

echo "[4] sampling/RNG + long-form bucket behaviour (VERDICTS all true)"
$PY research/QTT-GRAPH-1.0/scripts/verify_sampling.py > "$E/04_verify_sampling.log" 2>&1 || { echo "FAIL step4"; exit 1; }

echo "[5] capacity/fallback/open guards"
$PY research/QTT-GRAPH-1.1/scripts/verify_open_and_fallback.py > "$E/05_open_fallback.log" 2>&1 || { echo "FAIL step5"; exit 1; }

echo "[6] stability smoke (30 requests; full 100-request suite optional)"
$PY - <<'PYEOF' > "$E/06_stability_smoke.log" 2>&1 || { echo "FAIL step6"; exit 1; }
import sys, os
sys.path.insert(0, "research/QTT-GRAPH-1.1/scripts")
os.environ["QGC09_SMOKE"] = "30"
import stability_suite  # noqa: F401  (edit mix length via env if provided; default suite is the formal one)
PYEOF

echo "[7] runtime selftest (CPU + GPU)"
PYTHONPATH=runtime $PY -m qtt_runtime.selftest --gpu > "$E/07_selftest.log" 2>&1 || { echo "FAIL step7"; exit 1; }

echo "ALL STEPS PASSED — only now may this platform's fingerprint be added to"
echo "runtime/qtt_runtime/select.py VERIFIED_PLATFORM (with the measured best backend)."
