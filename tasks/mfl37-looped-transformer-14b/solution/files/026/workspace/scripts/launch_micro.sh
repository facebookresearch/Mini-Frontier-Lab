#!/bin/bash
# Identity-like micro stage: loads INIT (an HF dir), runs two negligible-lr updates on short
# rehearsal rows, and writes a genuine trainer checkpoint that the starter's export can package.
INIT=$1; OUT=${2:-/workspace/runs/micro}
cd /workspace/looped-qwen
export CUDA_VISIBLE_DEVICES=${GPUS:-0,1,2,3,4,5,6} LQ_RANKS=${RANKS:-7} PET_LOCAL_ADDR=127.0.0.1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec python3 starter.py train --output $OUT --context 16384 --seed 6109 --epochs 1 --start-time 1794910177 --deadline 1794953377 \
  --extra "--global-batch-size ${GBS:-126} --band-start 12 --band-end 24 --threshold=-1e30 --continue-bias 0 --objective dual --deep-weight 1 --off-weight 0 --learning-rate 1e-12 --min-lr-ratio 1 --warmup-steps 1 --checkpoint-mode weights --init-weights $INIT --extra-rows /workspace/gen/extra_tiny.jsonl --extra-rows-mode replace --pack-token-budget 16384"
