#!/usr/bin/env bash
# download_models_bg.sh — background fetch of the three mission-critical model
# repositories (12Hz tokenizer, 1.7B VoiceDesign, 1.7B Base) into <repo>/models/.
# ModelScope first (the validated channel on this CN network), hf-mirror.com
# fallback. Resume-safe: completed targets are skipped, partial transfers
# continue where they left off. Per-repo failures do not abort the rest.
#
# Run in the background; log goes to artifacts/QTT-GRAPH-1.0/logs/.
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
MODELS="$REPO/models"
LOGS="$REPO/artifacts/QTT-GRAPH-1.0/logs"
mkdir -p "$MODELS" "$LOGS"
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1

have_weights() {  # complete iff OUR OWN .ok marker exists (written only after a
    local d="$1"    # fully successful transport pass; a config.json + partial
    [[ -f "$d/.ok" ]]  # *.safetensors left by an interrupted transfer must NOT
}                      # be mistaken for complete — transports resume natively

for repo_id in Qwen/Qwen3-TTS-Tokenizer-12Hz Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign Qwen/Qwen3-TTS-12Hz-1.7B-Base; do
    name="${repo_id#*/}"
    target="$MODELS/$name"
    if have_weights "$target"; then
        echo "==> $name already complete, skipping"
        continue
    fi
    echo "==> [$(date +%H:%M:%S)] downloading $repo_id via ModelScope"
    if uv run --python 3.12 --with modelscope python -I - "$repo_id" "$target" <<'PYEOF'
import sys
from modelscope import snapshot_download
repo_id, target = sys.argv[1], sys.argv[2]
snapshot_download(repo_id, local_dir=target)
print("MS-OK", repo_id)
PYEOF
    then
        touch "$target/.ok"
        continue
    fi
    echo "==> ModelScope failed for $repo_id — trying hf-mirror"
    if uv run --python 3.12 --with huggingface_hub python -I - "$repo_id" "$target" <<'PYEOF'
import os, sys
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
from huggingface_hub import snapshot_download
repo_id, target = sys.argv[1], sys.argv[2]
snapshot_download(repo_id, local_dir=target)
print("HFM-OK", repo_id)
PYEOF
    then
        touch "$target/.ok"
        continue
    fi
    echo "!! BOTH SOURCES FAILED for $repo_id — manual download needed"
done
echo "MODEL-DOWNLOAD-BG-DONE"