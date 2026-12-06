#!/usr/bin/env bash
# Fit the real verification boundaries and the conditional past-branch bank.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd);work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --standalone --nproc-per-node=7 "$src/train.py" "$work_dir" boundary \
  --resume "$work_dir/runs/rich/student.safetensors" --dataset "$work_dir/boundary" --bank --focus 1. --block-grad .55 \
  --depth 8 --width 2048 --expansion 4096 --embed 768 --blocks 2 --window 96 --remote 6 \
  --landmarks 64 --semantic .20 --memory-latents --aux .08 --stable-loss --expert \
  --full-taps 1024 --neighbor-span 4 --delta-rank 128 --native-rank 768 \
  --average-checkpoints --steps 17000 --batch 160 --lr .000095 --cap 900000 --val-every 1000 --val 36000 --val-cap 120000 \
  > "$work_dir/logs/train_boundary.log" 2>&1
python3 "$src/pack.py" "$work_dir" boundary "$work_dir/ckpt/boundary"
