#!/usr/bin/env bash
# Exports a merged Hugging Face model to GGUF for Ollama: convert -> quantize -> Modelfile.
#
#   bash training/runpod/export_gguf.sh MERGED_DIR OUT_DIR NAME
#   bash training/runpod/export_gguf.sh runs/lora-typhoon/merged runs/lora-typhoon/gguf qgen-typhoon-sft
#   bash training/runpod/export_gguf.sh --modelfile-only FROM > Modelfile    # just print a Modelfile
#
# Steps (on the pod; CPU only, ~10 min for the 4B model):
#   1. clone llama.cpp at LLAMA_CPP_TAG and make a separate venv with its converter requirements
#      (they pin their own torch/transformers, so they must not share the training venv)
#   2. convert_hf_to_gguf.py MERGED_DIR -> NAME-f16.gguf (OUTTYPE; train_lora.py saves float16,
#      which keeps more of the LoRA update than bf16). The converter copies
#      chat_template.jinja into the GGUF as tokenizer.chat_template; we check that it did.
#   3. build llama-quantize (CPU) and write NAME-Q4_K_M.gguf and NAME-Q8_0.gguf
#   4. write a Modelfile per quantization with an explicit TEMPLATE (training/runpod/chatml.gotmpl), the
#      Go-template form of the Typhoon/Qwen ChatML format, so the prompt format never depends on how
#      an Ollama version treats the GGUF's own template (see training/cards/chat_template.md), plus SHA256SUMS
#
# Then on the local workstation, in the folder with the downloaded files:
#   ollama create qgen-typhoon-sft -f Modelfile
#   uv run python training/check_sft_data.py --template-only \
#       --ollama-model qgen-typhoon-sft --live-ollama --require-template-match
#
# Knobs (environment): QUANTS (default "Q4_K_M Q8_0"), OUTTYPE (f16), LLAMA_CPP_DIR, CONVERT_VENV, JOBS.
set -euo pipefail

LLAMA_CPP_TAG="b11932"          # llama.cpp release of 2026-10-27
CMAKE_VERSION="3.31.6"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-/workspace/llama.cpp}"
CONVERT_VENV="${CONVERT_VENV:-/workspace/convert-venv}"
QUANTS="${QUANTS:-Q4_K_M Q8_0}"
OUTTYPE="${OUTTYPE:-f16}"       # GGUF type before quantization: f16 (matches the merged float16) or bf16
JOBS="${JOBS:-$(nproc 2>/dev/null || echo 4)}"

modelfile() {
    # Prints an Ollama Modelfile for one GGUF (or an existing Ollama model) with our template.
    local from="$1"
    printf 'FROM %s\n\nTEMPLATE """%s"""\n\nPARAMETER stop "<|im_end|>"\nPARAMETER stop "<|im_start|>"\n' \
        "$from" "$(cat "$HERE/chatml.gotmpl")"
}

if [[ "${1:-}" == "--modelfile-only" ]]; then
    modelfile "${2:?usage: export_gguf.sh --modelfile-only FROM}"
    exit 0
fi

MERGED_DIR="${1:?usage: export_gguf.sh MERGED_DIR OUT_DIR NAME}"
OUT_DIR="${2:?usage: export_gguf.sh MERGED_DIR OUT_DIR NAME}"
NAME="${3:?usage: export_gguf.sh MERGED_DIR OUT_DIR NAME}"
[[ -f "$MERGED_DIR/config.json" ]] || { echo "no config.json in $MERGED_DIR (run train_lora.py --merge)"; exit 1; }
[[ -f "$MERGED_DIR/chat_template.jinja" ]] || echo "warning: $MERGED_DIR has no chat_template.jinja"
mkdir -p "$OUT_DIR"
START=$(date +%s)

echo "== 1. llama.cpp $LLAMA_CPP_TAG and converter venv"
if [[ ! -d "$LLAMA_CPP_DIR/.git" ]]; then
    git clone --depth 1 --branch "$LLAMA_CPP_TAG" https://github.com/ggml-org/llama.cpp "$LLAMA_CPP_DIR"
fi
if [[ ! -x "$CONVERT_VENV/bin/cmake" ]]; then    # cmake is installed last: its absence means "not set up"
    [[ -x "$CONVERT_VENV/bin/python" ]] || uv venv "$CONVERT_VENV" --python 3.12
    # llama.cpp's requirements add PyTorch's CPU index. uv's default (first-index) then looks for every
    # package there only and fails on cmake==3.31.6 (observed on the first pod run); best-match lets each
    # package come from whichever of the two official indexes has the pinned version.
    uv pip install --python "$CONVERT_VENV/bin/python" --index-strategy unsafe-best-match \
        -r "$LLAMA_CPP_DIR/requirements/requirements-convert_hf_to_gguf.txt" "cmake==$CMAKE_VERSION"
fi
PY="$CONVERT_VENV/bin/python"

FULL="$OUT_DIR/$NAME-$OUTTYPE.gguf"
echo "== 2. convert $MERGED_DIR -> $FULL"
"$PY" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$MERGED_DIR" --outtype "$OUTTYPE" --outfile "$FULL" --model-name "$NAME"
"$PY" - "$FULL" "$LLAMA_CPP_DIR/gguf-py" <<'EOF'
import sys
sys.path.insert(0, sys.argv[2])
from gguf import GGUFReader
reader = GGUFReader(sys.argv[1])
field = reader.fields.get("tokenizer.chat_template")
if field is None:
    sys.exit("tokenizer.chat_template is missing from the GGUF")
template = bytes(field.parts[field.data[0]]).decode("utf-8")
print(f"tokenizer.chat_template present ({len(template)} chars, think handling: {'<think>' in template})")
EOF

echo "== 3. llama-quantize: $QUANTS"
QUANTIZE="$LLAMA_CPP_DIR/build/bin/llama-quantize"
if [[ ! -x "$QUANTIZE" ]]; then
    command -v g++ >/dev/null || { apt-get update -qq && apt-get install -y -qq build-essential; }
    "$CONVERT_VENV/bin/cmake" -S "$LLAMA_CPP_DIR" -B "$LLAMA_CPP_DIR/build" \
        -DGGML_CUDA=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    "$CONVERT_VENV/bin/cmake" --build "$LLAMA_CPP_DIR/build" --target llama-quantize -j "$JOBS"
fi
for quant in $QUANTS; do
    "$QUANTIZE" "$FULL" "$OUT_DIR/$NAME-$quant.gguf" "$quant"
done

echo "== 4. Modelfiles and checksums"
first=""
for quant in $QUANTS; do
    modelfile "./$NAME-$quant.gguf" > "$OUT_DIR/Modelfile.$quant"
    first="${first:-$quant}"
done
cp "$OUT_DIR/Modelfile.$first" "$OUT_DIR/Modelfile"
(cd "$OUT_DIR" && sha256sum ./*.gguf > SHA256SUMS)
ls -la "$OUT_DIR"
echo "export took $(( $(date +%s) - START )) s"
cat <<EOF

Download (from Git Bash on Windows), then import:
  scp -P <port> root@<ip>:$OUT_DIR/{$NAME-$first.gguf,Modelfile,SHA256SUMS} .
  ollama create $NAME -f Modelfile
  ollama show --template $NAME
EOF
