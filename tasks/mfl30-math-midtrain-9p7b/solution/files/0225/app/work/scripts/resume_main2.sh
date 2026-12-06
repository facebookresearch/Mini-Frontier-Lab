#!/usr/bin/env bash
# resume_main2.sh <step of saved ckpt in runs/main> <total steps> [extra trainer args] -- restart after a crash (fresh Adam state)
STEP=$1; TOTAL=$2; shift 2
cd /app/work
CK=runs/main/hf_step$(printf %05d $STEP)
[ -f $CK/data_state.json ] || { echo "no $CK/data_state.json"; exit 1; }
MV=$(python3 -c "import json;print(json.load(open('$CK/data_state.json')).get('mix_version',0))")
MIX=configs/main_v0.json; [ "$MV" != "0" ] && MIX=runs/main/mix_v$MV.json
cp runs/main/run_config.json runs/main/run_config.before_resume_$STEP.json 2>/dev/null
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nohup torchrun --standalone --nproc_per_node 8 scripts/train_cpt2.py \
  --model_path $CK --mix $MIX --mix_version $MV --out_dir runs/main --start_step $STEP --data_state $CK/data_state.json \
  --total_steps $TOTAL --global_batch 128 --micro_bs 4 --warmup_steps 60 --lr 1e-4 --decay linear --final_lr_frac 0 \
  --eval_every 100 --eval_docs "stackexchange_general=256,math_stackexchange=64,arxiv_math=32" \
  --compile --no_ac_layers 13 --seed 1 "$@" >> logs/main.log 2>&1 &
echo $! > runs/main/torchrun.pid
echo "resumed from $CK (mix version $MV) pid $(cat runs/main/torchrun.pid)"
