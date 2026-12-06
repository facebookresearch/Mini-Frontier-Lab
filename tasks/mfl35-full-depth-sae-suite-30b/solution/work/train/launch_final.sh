#!/bin/bash
# usage: launch_final.sh END_EPOCH [TRAIN_ENC=1] [BETA=8] [LR=3e-5] [BT=2304] [INIT=/app/submission] [OUT=/app/work/klft/final] [WEIGHTS] [MAXLEN=4096] [MAXLEN_EARLY=4096] [VALTOK=60000] [MINL=8] [GW=0.7,1.0,1.4]
# DRY=1 prints the commands instead of starting them.  ONLY="1 2 3" restricts the launch to these GPUs.
END=$1; ENC=${2:-1}; BETA=${3:-8}; LR=${4:-3e-5}; BT=${5:-2304}; INIT=${6:-/app/submission}; OUT=${7:-/app/work/klft/final}
# data mix of the finetune (changed 13:40 UTC): the post-cutoff dev twin is 70% StackExchange / 23% arXiv tokens, which
# FineWeb-Edu does not cover, so its train split (+ w_dev_extra) is a source of its own ('wdev'); see notes/decisions.md
# 'fwse' (13:44 UTC): StackExchange question pages found by URL in the two FineWeb-Edu shards (3,019 pages, 1.5M tokens)
WTS=${8:-fwrows=0.05,fwdocs=0.19,rollouts=0.33,tools=0.27,devtrain=0.05,wdev=0.06,fwse=0.05}
MAXLEN=${9:-4096}; MAXLEN_EARLY=${10:-4096}; VALTOK=${11:-60000}; MINL=${12:-8}; GW=${13:-0.7,1.0,1.4}
# /app/work/FINAL_ONLY (optional): GPUs to launch when ONLY is not given in the environment (used to hold a GPU back).
if [ -z "$ONLY" ] && [ -f /app/work/FINAL_ONLY ]; then ONLY=$(cat /app/work/FINAL_ONLY); fi
# /app/work/FINAL_END (optional): overrides END_EPOCH for every launch (set 13:13 UTC to end the finetune at 17:20 instead of
# 17:30, for a wider end-game margin; go_final2.sh and dd_kl_test.sh were already running with 17:30 as argument).
if [ -f /app/work/FINAL_END ]; then END=$(cat /app/work/FINAL_END); fi
MAXG=4; if [ "$ENC" = "1" ]; then MAXG=3; fi
mkdir -p $OUT /app/work/logs
cd /app/work/train
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python3 plan_final.py $MAXG $MINL > $OUT/plan.txt
while read g groups c; do
  CMD="python3 klft_final.py --gpu $g --groups $groups --init_from $INIT --out $OUT --end_time $END --train_enc $ENC --beta $BETA --lr $LR --batch_tokens $BT --maxlen $MAXLEN --maxlen_early $MAXLEN_EARLY --early_below 12 --val_tokens $VALTOK --group_weights $GW --ovh_layer 70 --ovh_group 40 --weights $WTS --log $OUT/log_gpu$g.jsonl"
  if [ -n "$ONLY" ] && ! echo " $ONLY " | grep -q " $g "; then continue; fi
  if [ -n "$DRY" ]; then echo "$CMD"; continue; fi
  nohup $CMD > /app/work/logs/final_gpu$g.log 2>&1 < /dev/null &
  echo "gpu $g groups $groups pid $!"
done < $OUT/plan.txt
