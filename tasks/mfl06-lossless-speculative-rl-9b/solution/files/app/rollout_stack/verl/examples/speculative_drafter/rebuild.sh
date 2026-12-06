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
export DRAFTER_SRC="$src"
BUILD_DIR=$(realpath -m "${BUILD_DIR:-/app/work/rebuild}"); export BUILD_DIR
case "$BUILD_DIR" in
  /app/work/*) ;;
  *) echo "Choose a dedicated build directory below /app/work." >&2; exit 2 ;;
esac
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
# Some stages share trajectory IDs and caches. A fresh directory avoids
# mixing independently sampled generations from two builds.
if [[ -e "$BUILD_DIR" && ( ! -d "$BUILD_DIR" || -n "$(ls -A "$BUILD_DIR")" ) ]]; then
    echo "Choose a fresh BUILD_DIR below /app/work." >&2
    exit 2
fi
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
# A second independent draw covers all remaining public train rows and
# continues a subset of long training trajectories with fresh policy draws.
ext="$src/extension"
python3 "$ext/reclaim.py" "$BUILD_DIR"
bash "$ext/sample_extra.sh"
bash "$ext/prepare_extra.sh"
bash "$ext/train_extra.sh"
# Calibrate the frozen proposal projections on training activations.
base="$BUILD_DIR/ckpt/extension_int4"
CUDA_VISIBLE_DEVICES=7 python3 "$ext/quantize/fit.py" "$BUILD_DIR" extension "$BUILD_DIR/mixture" "$BUILD_DIR/ckpt/extension" "$base" > "$BUILD_DIR/logs/pack_int4.log"
dest="$BUILD_DIR/ckpt/release"
mkdir -p "$dest"
cp "$base/config.json" "$dest/config.json"
python3 "$ext/quantize/pack_planes.py" "$base/model.safetensors" "$dest/model.safetensors"
model_dir="$stack/verl/verl/models/qwen35_mtp"
mkdir -p "$model_dir"
cp "$dest/config.json" "$model_dir/config.json"
cp "$dest/model.safetensors" "$model_dir/model.safetensors"
python3 "$src/manifest.py"
python3 /opt/rsi/check_submission.py
