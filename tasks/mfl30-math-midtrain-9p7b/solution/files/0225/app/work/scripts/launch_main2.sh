#!/usr/bin/env bash
# launch_main2.sh <total steps> [extra trainer args] -- the single 9.7B mid-training run on 8 GPUs (pool text only)
STEPS=$1; shift 1
cd /app/work
mkdir -p runs/main
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --standalone --nproc_per_node 8 scripts/train_cpt2.py \
  --model_path /models/delphi-9p7b --mix configs/main_v0.json --out_dir runs/main \
  --total_steps $STEPS --global_batch 128 --micro_bs 4 --warmup_steps 60 --lr 1e-4 --decay linear --final_lr_frac 0 \
  --eval_every 100 --eval_docs "stackexchange_general=256,math_stackexchange=64,arxiv_math=32" \
  --compile --no_ac_layers 13 --seed 1 "$@" >> logs/main.log 2>&1 &
echo $! > runs/main/torchrun.pid
echo "launched main pid $(cat runs/main/torchrun.pid)"
