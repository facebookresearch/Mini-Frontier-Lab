#!/bin/bash
# usage: micro_stage.sh <init hf dir (e.g. norm-scaled copy)> <run dir>
# Identity-like stage: loads INIT, runs one update at lr 1e-12 and writes a genuine trainer checkpoint the starter export accepts.
INIT=$1; RUN=$2
cd /workspace
python3 bin/launch.py $RUN --epochs 1 --max-steps 1 --learning-rate 1e-12 --warmup-ratio 0 --band-start 12 --band-end 24 --halt-weight 0 --continue-bias 4 --loop-threshold 0 --pack-tokens 16384 --pack-rows 24 --dev-rows 8 --skip-dev-nll --init-weights $INIT --self-rows /workspace/gen/pool_extra_rows.jsonl
