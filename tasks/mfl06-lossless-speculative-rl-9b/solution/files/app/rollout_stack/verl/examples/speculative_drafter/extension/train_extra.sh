#!/usr/bin/env bash
# Refine the frozen student on a new draw of live verification boundaries,
# mixed with one third of the preceding wave to retain prefix diversity.
set -euo pipefail
src=${DRAFTER_SRC:-$(cd "$(dirname "$0")/.." && pwd)};work_dir=${BUILD_DIR:-/app/work/rebuild}
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --standalone --nproc-per-node=7 "$src/train.py" "$work_dir" extension \
  --resume "$work_dir/runs/boundary/student.safetensors" --dataset "$work_dir/mixture" --bank --focus 1.25 --block-grad .7 \
  --depth 8 --width 2048 --expansion 4096 --embed 768 --blocks 2 --window 96 --remote 6 \
  --landmarks 64 --semantic .20 --memory-latents --aux .08 --stable-loss --expert \
  --full-taps 1024 --neighbor-span 4 --delta-rank 128 --native-rank 768 \
  --average-checkpoints --refresh-at 7401 --span-finetune --steps 16200 --batch 160 --lr .000065 --cap 900000 --val-every 1000 --val 36000 --val-cap 120000 \
  > "$work_dir/logs/train_extension.log" 2>&1
CUDA_VISIBLE_DEVICES=0 python3 "$src/fit_temperature.py" "$work_dir" extension --dataset "$work_dir/mixture" > "$work_dir/logs/temperature_extension.log"
python3 "$src/pack.py" "$work_dir" extension "$work_dir/ckpt/extension" --temperature "$work_dir/runs/extension/temperature.json"
