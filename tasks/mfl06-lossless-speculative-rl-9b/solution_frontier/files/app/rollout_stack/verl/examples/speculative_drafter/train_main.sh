#!/usr/bin/env bash
# Unattended first training stage, using one shard of the uniformly selected
# target-sampled prefixes per DDP rank. All training and optimizer state is build-only.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
work_dir=${BUILD_DIR:-/app/work}
export OMP_NUM_THREADS=2 TORCHINDUCTOR_COMPILE_THREADS=1 TOKENIZERS_PARALLELISM=false
CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6 torchrun --standalone --nproc-per-node=7 "$src/train.py" "$work_dir" main \
  --depth 8 --width 2048 --expansion 4096 --embed 768 --blocks 2 --window 96 --remote 6 \
  --landmarks 64 --semantic .35 --memory-latents --aux .12 --stable-loss --expert \
  --steps 34000 --batch 192 --lr .00045 --warm .20 --cap 1750000 \
  --val-every 2000 --val 36000 --val-cap 120000 > "$work_dir/logs/train_main.log" 2>&1
python3 "$src/pack.py" "$work_dir" main "$work_dir/ckpt/main"
