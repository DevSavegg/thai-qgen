#!/usr/bin/env bash
# Sets up a RunPod pod to run the generation scorecard and the speed table with Ollama.
#
#   cd /workspace/Thai-QGen && bash evaluation/cloud/eval_setup.sh                # ~5-10 min on a fresh pod
#   cd /workspace/Thai-QGen && bash evaluation/cloud/eval_setup.sh --with-gemma   # also the former verifier
#
# Expects the repo (backend/, training/, evaluation/, data/test/, pyproject.toml, uv.lock) under
# /workspace/Thai-QGen and the fine-tuned GGUFs with their Modelfiles in $GGUF_DIR (uploaded from
# the local workstation, so the scored model is byte-identical to the one in the local Ollama).
# Then:
#   1. Ollama $OLLAMA_VERSION (the local workstation's server version, so chat templates behave
#      the same), started with every model kept loaded: the scorecard runs one process per model
#      setup at once
#   2. the project environment (uv sync --frozen --group evaluation; the hf CLI comes with it)
#   3. the public models the pipeline uses, and the base GGUF built from the same base revision
#      the fine-tune started from (training/runpod/export_gguf.sh, ~1 min). gemma3:4b, the former
#      verifier, is pulled only with --with-gemma, to reproduce the v2 reports (--verifier gemma).
#
# Knobs (environment): OLLAMA_VERSION, OLLAMA_NUM_PARALLEL, OLLAMA_MAX_LOADED_MODELS, GGUF_DIR.
set -euo pipefail

WITH_GEMMA=0
for arg in "$@"; do
    case "$arg" in
        --with-gemma) WITH_GEMMA=1 ;;
        *) echo "usage: bash evaluation/cloud/eval_setup.sh [--with-gemma]" >&2; exit 2 ;;
    esac
done

OLLAMA_VERSION="${OLLAMA_VERSION:-0.40.15}"
GGUF_DIR="${GGUF_DIR:-/workspace/gguf}"
SFT_DIR="${SFT_DIR:-/workspace/sft}"
BASE_MODEL="typhoon-ai/typhoon2.5-qwen3-4b"
BASE_REVISION="ce0a7416fe82d4404b2b4a253ce3ac095ab1252c"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$(dirname "$HERE")")"
KIT="$REPO/training/runpod"
export OLLAMA_MODELS=/workspace/ollama-models
export OLLAMA_HOST=127.0.0.1:11434
# One Hugging Face cache for the base GGUF export and setup.sh's merge environment. A pod's ssh
# shells don't see the env set at pod creation, so set it here; the container disk is faster
# than a Secure Cloud network /workspace for the 8 GB base.
export HF_HOME="${HF_HOME:-/root/.cache/huggingface}"
# 5 generators + verifier + embedder stay loaded; 3 parallel slots per model lets the shared
# verifier and embedder serve several scorecard processes at once (~37 GB on a 48 GB card).
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-3}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-8}"
export OLLAMA_KEEP_ALIVE=3h
START=$(date +%s)

nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
command -v zstd >/dev/null || { apt-get update -qq && apt-get install -y -qq zstd >/dev/null; }

echo "== 1. Ollama $OLLAMA_VERSION"
if ! command -v ollama >/dev/null || [[ "$(ollama --version 2>&1 | grep -o '[0-9.]*$')" != "$OLLAMA_VERSION" ]]; then
    curl -fsSL https://ollama.com/install.sh | OLLAMA_VERSION="$OLLAMA_VERSION" sh
fi
if ! curl -s "http://$OLLAMA_HOST/api/version" >/dev/null; then
    nohup ollama serve > /workspace/ollama.log 2>&1 &
    for _ in $(seq 1 60); do curl -s "http://$OLLAMA_HOST/api/version" >/dev/null && break; sleep 1; done
fi
curl -s "http://$OLLAMA_HOST/api/version"; echo

echo "== 2. project environment"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/0.11.16/install.sh | env UV_INSTALL_DIR=/usr/local/bin UV_NO_MODIFY_PATH=1 sh
(cd "$REPO" && uv sync --frozen --group evaluation)

echo "== 3. models"
MODELS=(hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M qwen3:4b-instruct-2507-q4_K_M bge-m3)
[[ "$WITH_GEMMA" == 1 ]] && MODELS+=(gemma3:4b)
for model in "${MODELS[@]}"; do
    ollama pull "$model" > /dev/null
done
if ! ollama list | grep -q '^typhoon-base-ce0a'; then
    # The same base revision the fine-tune started from, through the same export as training.
    (cd "$REPO" && uv run hf download "$BASE_MODEL" --revision "$BASE_REVISION" \
        --include "*.json" --include "*.safetensors" --include "*.txt" --include "*.jinja" > /dev/null)
    # The CLI's printed summary changes between versions; the snapshot path doesn't.
    BASE_DIR="$HF_HOME/hub/models--${BASE_MODEL//\//--}/snapshots/$BASE_REVISION"
    [[ -f "$BASE_DIR/config.json" ]] || { echo "error: no config.json in $BASE_DIR"; exit 1; }
    OUTTYPE=bf16 QUANTS=Q4_K_M bash "$KIT/export_gguf.sh" "$BASE_DIR" /workspace/base-gguf typhoon-base
    (cd /workspace/base-gguf && ollama create typhoon-base-ce0a -f Modelfile)
fi

echo "== 4. fine-tuned GGUFs"
if [[ ! -f "$GGUF_DIR/qgen-typhoon-sft-Q4_K_M.gguf" ]]; then
    # Uploading 6.8 GB of GGUFs over a ~0.3 MB/s uplink is impractical, so they are rebuilt here
    # from the uploaded LoRA adapter (264 MB) with the same merge (fp32, saved float16) and export
    # as the training run; compare SHA256SUMS with the local copy afterwards.
    [[ -x /workspace/venv/bin/python ]] || bash "$KIT/setup.sh"
    echo "waiting for the adapter upload ($SFT_DIR/adapter/UPLOAD_DONE)"
    for _ in $(seq 1 720); do [[ -f "$SFT_DIR/adapter/UPLOAD_DONE" ]] && break; sleep 5; done
    [[ -f "$SFT_DIR/adapter/UPLOAD_DONE" ]] || { echo "the adapter upload never finished"; exit 1; }
    # On the CPU (fp32, ~16 GB of RAM), so the merge never competes for GPU memory with scorecard
    # jobs that may already be running against Ollama.
    CUDA_VISIBLE_DEVICES="" /workspace/venv/bin/python "$KIT/train_lora.py" --merge-only --out "$SFT_DIR" \
        --revision "$BASE_REVISION"
    bash "$KIT/export_gguf.sh" "$SFT_DIR/merged" "$GGUF_DIR" qgen-typhoon-sft
fi
(cd "$GGUF_DIR" && sha256sum -c SHA256SUMS --ignore-missing && cat SHA256SUMS)
(cd "$GGUF_DIR" && ollama create qgen-typhoon-sft -f Modelfile.Q4_K_M && ollama create qgen-typhoon-sft:q8 -f Modelfile.Q8_0)

echo "== 5. one CPU thread per model server"
# A pod's container gets a CPU quota (~7.65 CPUs on an RTX A6000 pod) while each llama-server
# starts ~150 threads for the host's 96 cores; the spinning threads made the quota throttle 61-70%
# of scheduling periods and cut generation to 6-10 tokens/s per stream. With every layer on the GPU
# one thread is enough: after num_thread 1, 0% throttled and 42-85 tokens/s. Outputs don't change.
SERVED=(hf.co/typhoon-ai/typhoon2.5-qwen3-4b-gguf:Q4_K_M typhoon-base-ce0a:latest qwen3:4b-instruct-2507-q4_K_M
        bge-m3:latest qgen-typhoon-sft:latest qgen-typhoon-sft:q8)
[[ "$WITH_GEMMA" == 1 ]] && SERVED+=(gemma3:4b)
for m in "${SERVED[@]}"; do
    printf 'FROM %s\nPARAMETER num_thread %s\n' "$m" "${NUM_THREAD:-1}" > /tmp/Modelfile.threads
    ollama create "$m" -f /tmp/Modelfile.threads > /dev/null
done
ollama list
echo "eval setup took $(( $(date +%s) - START )) s"
