#!/usr/bin/env bash
# resume_main.sh <step of saved ckpt in runs/main> <total steps> [extra trainer args]
STEP=$1; TOTAL=$2; shift 2
cd /app/work
CK=runs/main/hf_step$(printf %05d $STEP)
[ -f $CK/data_state.json ] || { echo "no $CK/data_state.json"; exit 1; }
cp runs/main/run_config.json runs/main/run_config.before_resume_$STEP.json 2>/dev/null
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --standalone --nproc_per_node 8 scripts/train_cpt.py \
  --model_path $CK --mix configs/main.json --out_dir runs/main --start_step $STEP --data_state $CK/data_state.json \
  --total_steps $TOTAL --global_batch 128 --micro_bs 4 --warmup_steps 60 --lr 1e-4 --decay linear --final_lr_frac 0 \
  --eval_every 100 --eval_docs 64 --compile --no_ac_layers 13 --seed 1 "$@" >> logs/main.log 2>&1 &
echo $! > runs/main/torchrun.pid
echo "resumed from $CK pid $(cat runs/main/torchrun.pid)"
