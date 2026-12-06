#!/usr/bin/env bash
# Turn verl's Megatron-Bridge Hugging Face export of one training step into a checkpoint with the start checkpoint's
# exact layout (tensor names / shapes / dtypes; the tensors the trainer does not export - the MTP head - copied from
# the start; config, tokenizer and chat template byte-identical to the start's).
#   export.sh <verl step dir, e.g. /app/work/ckpt/mix/global_step_50> <out dir>
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
STEP=${1:?step dir}; OUT=${2:?out dir}
HF=$(find "$STEP" -maxdepth 4 -name "model.safetensors.index.json" -path "*huggingface*" -printf "%h\n" | head -1)
[ -n "$HF" ] || { echo "no HF export under $STEP"; exit 1; }
echo "export from $HF -> $OUT"
rm -rf "$OUT.tmp"; mkdir -p "$OUT.tmp"
/workspace/verl/.venv/bin/python "$HERE/base/finalize_export.py" "$HF" "${START:-/model-cache/start}" "$OUT.tmp"
rm -rf "$OUT"; mv "$OUT.tmp" "$OUT"
