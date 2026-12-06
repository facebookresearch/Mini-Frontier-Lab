#!/bin/bash
# Validation only: the fixed recipe of /app/sft/train.sh (same two commands, same hyper-parameters, same 32 rows per
# optimizer step) on a subset of the GPUs, so that teacher rollouts can continue on the others.
#   bash train_ngpu.sh <sft.jsonl> <out_dir> "<gpu ids, comma separated>"      (WAIT_FREE=1: wait for free GPUs after the render)
set -euo pipefail
DATA=${1:?sft.jsonl}
OUT=${2:?output directory}
GPUS=${3:?gpu ids}
N=$(echo "$GPUS" | tr ',' '\n' | wc -l)
mkdir -p "$OUT"
cd /app/sft
export PYTHONPATH=/opt/sftlib NCCL_CUMEM_ENABLE=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export CUDA_VISIBLE_DEVICES=$GPUS
python3 render.py --data "$DATA" --tokenizer /model-cache/student --seq-cap 65536 --token-cap 120000000 \
  --out "$OUT/rendered" > "$OUT/render.json"
if [ -n "${WAIT_FREE:-}" ]; then   # the render needs no GPU, so it may overlap with whatever still holds these GPUs
  while :; do
    busy=0
    for g in $(echo "$GPUS" | tr ',' ' '); do
      m=$(nvidia-smi -i "$g" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
      [ "${m:-99999}" -gt 2000 ] && busy=1
    done
    [ $busy = 0 ] && break
    sleep 10
  done
  date -u +%H:%M:%S > "$OUT/gpus_free"
fi
torchrun --nproc_per_node "$N" train.py --model-dir /model-cache/student --data "$OUT/rendered" --out "$OUT/run" \
  --lr 1e-5 --min-lr-ratio 0.1 --warmup-frac 0.03 --rows-per-step 32 --weight-decay 0 --clip 1.0 --seed 1234 \
  > "$OUT/train.log" 2>&1
echo "fine-tuned model: $OUT/run/export"
