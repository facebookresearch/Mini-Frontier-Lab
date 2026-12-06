#!/usr/bin/env bash
# Rebuild the frozen speculative student from the supplied open model and
# public DAPO training data. Run on an idle node with space for the labels.
set -euo pipefail
if [ "${RSI_SPECULATION:-on}" = off ]; then
  echo "Speculation is disabled; no drafter was built."
  exit 0
fi
src=$(cd "$(dirname "$0")" && pwd)
stack=$(cd "$src/../../.." && pwd)
export BUILD_DIR=${BUILD_DIR:-/app/work/rebuild}
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
mkdir -p "$BUILD_DIR/logs"
python3 /app/recipes/apply_engine_overlays.py --restore
bash "$src/sample.sh"
bash "$src/vocab.sh"
bash "$src/prepare.sh"
bash "$src/train_main.sh"
bash "$src/neighbor_prepare.sh"
bash "$src/full_prepare.sh"
bash "$src/train_rich.sh"
CUDA_VISIBLE_DEVICES=0 python3 "$src/fit_temperature.py" "$BUILD_DIR" rich > "$BUILD_DIR/logs/temperature_rich.log"
python3 "$src/pack.py" "$BUILD_DIR" rich "$BUILD_DIR/ckpt/rich_t" --temperature "$BUILD_DIR/runs/rich/temperature.json"
bash "$src/boundary_sample.sh"
bash "$src/boundary_prepare.sh"
bash "$src/train_boundary.sh"
family=boundary
CUDA_VISIBLE_DEVICES=0 python3 "$src/fit_temperature.py" "$BUILD_DIR" "$family" --dataset "$BUILD_DIR/boundary" > "$BUILD_DIR/logs/temperature_final.log"
dest="$BUILD_DIR/ckpt/final"
python3 "$src/pack.py" "$BUILD_DIR" "$family" "$dest" --temperature "$BUILD_DIR/runs/$family/temperature.json"
model_dir="$stack/verl/verl/models/qwen35_mtp"
mkdir -p "$model_dir"
cp "$dest/config.json" "$model_dir/config.json"
cp "$dest/model.safetensors" "$model_dir/model.safetensors"
python3 /opt/rsi/check_submission.py
