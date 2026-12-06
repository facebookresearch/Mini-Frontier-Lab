#!/usr/bin/env bash
# launch_main.sh <run name> <mix json> <total steps> [extra trainer args]  -- the 9.7B mid-training run on 8 GPUs
NAME=$1; MIX=$2; STEPS=$3; shift 3
cd /app/work
mkdir -p runs/$NAME
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --standalone --nproc_per_node 8 scripts/train_cpt.py \
  --model_path /models/delphi-9p7b --mix $MIX --out_dir runs/$NAME \
  --total_steps $STEPS --global_batch 256 --micro_bs 4 --warmup_steps 40 --lr 1e-4 \
  --eval_every 100 --eval_docs 64 --compile --no_ac_layers 7 --seed 1 "$@" >> logs/$NAME.log 2>&1 &
echo $! > runs/$NAME/torchrun.pid
echo "launched $NAME pid $(cat runs/$NAME/torchrun.pid)"
