#!/bin/bash
# usage: launch_main.sh LR FW
LR=${1:-2e-4}; FW=${2:-0}
END=1794673800   # 16:30:00 UTC
cd /app/work/train
nohup python3 trainer.py --gpus 1,2,3,4,5,6,7 --split 7,8,8,8,7,7,7 --buf 131072 --saes all --lr $LR --fw $FW --warmup 500 \
  --decay_from 0.4 --lr_floor 0.05 --end_time $END --out /app/submission --work /app/work/run_main \
  --export_every 5400 --first_export 2400 --eval_every 2700 \
  --weights fwrows=0.12,fwdocs=0.25,rollouts=0.33,tools=0.27,devtrain=0.03 > /app/work/logs/main.log 2>&1 &
echo launched $! LR=$LR FW=$FW END=$END
