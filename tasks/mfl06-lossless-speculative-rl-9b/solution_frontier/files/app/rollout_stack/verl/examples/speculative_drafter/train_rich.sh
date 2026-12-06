#!/usr/bin/env bash
# Second stage: more of the policy residual, similar earlier contexts, and
# inexpensive depth-specific weight updates. All the labels come from the
# same local target rollouts as the first stage.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --standalone --nproc-per-node=7 "$src/train.py" "$work_dir" rich \
  --resume "$work_dir/runs/main/student.safetensors" --focus 1. --block-grad .55 \
  --depth 8 --width 2048 --expansion 4096 --embed 768 --blocks 2 --window 96 --remote 6 \
  --landmarks 64 --semantic .22 --memory-latents --aux .08 --stable-loss --expert \
  --full-taps 1024 --neighbor-span 4 --delta-rank 128 --native-rank 768 \
  --steps 24000 --batch 160 --lr .00012 --cap 1180000 --val-every 1500 --val 36000 --val-cap 120000 \
  > "$work_dir/logs/train_rich.log" 2>&1
python3 "$src/pack.py" "$work_dir" rich "$work_dir/ckpt/rich"
