#!/usr/bin/env bash
# setup_windows_env.sh — QTT-GRAPH-1.0 research environment, Windows native (gfx1100).
#
# Isolated repo-local .venv replicating the machine-validated AMD wheel stack
# (torch 2.12.0+rocm7.14.1 — byte-manifested SHA256 in the therock gfx1100
# wheelhouse — plus torchaudio 2.11.0+rocm7.14.1 from the AMD index), then the
# official baseline package qwen-tts==0.1.1 (pulls transformers==4.57.3,
# accelerate==1.12.0, gradio, librosa, soundfile, sox, onnxruntime, einops),
# then this repo's loader/downloader (editable, dev extras).
#
# Never touches pre-existing environments (image/.venv-repro etc.). Re-runnable.
# Probe step writes research/QTT-GRAPH-1.0/evidence/environment_fingerprint.json.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "$REPO"

WHEELHOUSE="C:/Users/Rocm/Desktop/YOLO/therock_validate_gfx1100/wheels"
PY="$REPO/.venv/Scripts/python.exe"

if [[ ! -x "$PY" ]]; then
    echo "==> [0/5] creating .venv (uv, python 3.12, seeded)"
    uv venv "$REPO/.venv" --python 3.12 --seed
fi

# NOTE on wheel sources: the local therock wheelhouse (YOLO/…) only carries the
# ROCm 10.1 SDK wheels for the torch 2.14 stack — the torch 2.12.0+rocm7.14.1
# frontend requires rocm==7.14.1 → rocm-sdk-{core,libraries,device-gfx1100}
# ==7.14.1, which exist only on the AMD index. The validated quickstart.ps1
# command shape (qwen-image-rocm, same machine) is therefore used verbatim.

echo "==> [1/5] pinned AMD ROCm wheel stack from repo.amd.com (validated command)"
"$PY" -m pip install --index-url https://repo.amd.com/rocm/whl-multi-arch/ \
    "torch[device-gfx1100]==2.12.0+rocm7.14.1" \
    "torchaudio==2.11.0+rocm7.14.1"

echo "==> [2/5] skipped (torchaudio installed in step 1; torchvision not needed for TTS)"

echo "==> [3/5] official baseline package qwen-tts==0.1.1"
"$PY" -m pip install "qwen-tts==0.1.1"

echo "==> [4/5] this repo (loader/downloader) + dev extras"
"$PY" -m pip install --no-input -e ".[dev]"

echo "==> [5/5] probe + environment fingerprint"
"$PY" - <<'EOF'
import json, platform, sys
import torch
assert torch.version.hip, "not a HIP build"
assert torch.cuda.is_available(), "no HIP device visible"
name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
assert cap == (11, 0), f"expected gfx1100, got gfx{cap[0]}{cap[1]}"
import torchaudio
import transformers
import accelerate
import qwen_tts  # full official import chain (sox/onnxruntime/librosa) on Windows
import qwen3_tts_rocm
from importlib.metadata import version as pv
fp = {
    "os": platform.platform(),
    "python": sys.version.split()[0],
    "torch": torch.__version__,
    "hip": torch.version.hip,
    "gpu": name,
    "gfx": "gfx1100",
    "torchaudio": torchaudio.__version__,
    "transformers": transformers.__version__,
    "accelerate": accelerate.__version__,
    "qwen_tts": pv("qwen-tts"),
    "modelscope": pv("modelscope"),
    "huggingface_hub": pv("huggingface-hub"),
}
with open("research/QTT-GRAPH-1.0/evidence/environment_fingerprint.json", "w", encoding="utf-8") as f:
    json.dump(fp, f, indent=2)
print("ENV-OK", json.dumps(fp))
EOF
echo "SETUP-WINDOWS-ENV-OK"