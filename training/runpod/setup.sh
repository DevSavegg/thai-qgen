#!/usr/bin/env bash
# Installs the pinned training stack on a RunPod pod and pre-downloads the base model.
#
#   cd /workspace/Thai-QGen && bash training/runpod/setup.sh          # ~5 min on a fresh pod
#
# Creates /workspace/venv (Python 3.12, uv) so nothing depends on the image's own Python or torch:
#   1. uv (pinned) into /usr/local/bin
#   2. torch 2.14.1 CUDA 12.6 build from PyTorch's index
#   3. training/runpod/requirements.txt with training/runpod/constraints.txt (the CPU smoke run's exact versions)
#   4. the base model at a pinned revision into $HF_HOME (on the /workspace volume)
# and prints the GPU, CUDA and library versions it ended up with.
#
# Knobs (environment): VENV, HF_HOME, TORCH_INDEX, BASE_MODEL, BASE_REVISION, SKIP_DOWNLOAD=1.
set -euo pipefail

UV_VERSION="0.11.16"
TORCH_VERSION="2.14.1"
TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu126}"
BASE_MODEL="${BASE_MODEL:-typhoon-ai/typhoon2.5-qwen3-4b}"
BASE_REVISION="${BASE_REVISION:-ce0a7416fe82d4404b2b4a253ce3ac095ab1252c}"   # main on 2026-11-07
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV="${VENV:-/workspace/venv}"
export HF_HOME="${HF_HOME:-/workspace/hf-cache}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-/workspace/uv-cache}"
START=$(date +%s)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

if ! command -v uv >/dev/null || [[ "$(uv --version | awk '{print $2}')" != "$UV_VERSION" ]]; then
    curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
fi

[[ -x "$VENV/bin/python" ]] || uv venv "$VENV" --python 3.12
uv pip install --python "$VENV/bin/python" "torch==$TORCH_VERSION" --index-url "$TORCH_INDEX"
uv pip install --python "$VENV/bin/python" -r "$HERE/requirements.txt" -c "$HERE/constraints.txt"

if [[ "${SKIP_DOWNLOAD:-0}" != "1" ]]; then
    "$VENV/bin/hf" download "$BASE_MODEL" --revision "$BASE_REVISION" \
        --include "*.json" --include "*.safetensors" --include "*.txt" --include "*.jinja"
fi

"$VENV/bin/python" - <<'EOF'
import importlib.metadata as md
import torch
print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "bf16", torch.cuda.is_bf16_supported())
for name in ("transformers", "peft", "trl", "datasets", "accelerate", "bitsandbytes"):
    print(name, md.version(name))
EOF
echo "setup took $(( $(date +%s) - START )) s. Activate with: source $VENV/bin/activate"
