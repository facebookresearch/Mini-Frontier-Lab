#!/bin/bash
# Reproduces /app/submission/checkpoint from /model-cache/base on one 8 x H200 node, in two stages:
#   1. supervised fine-tuning of the base on the 857 supplied trajectories (data/sft/agent_trajectories.jsonl.gz) with
#      /app/sft's renderer and trainer: sequence cap 65,536, token cap 150M, 4 epochs (113 updates), lr 1e-5 (cosine to
#      0.1x after a warm-up of max(3% of the steps, 5) steps), 32 rows per step, seed 1234, the chat format of
#      /app/sft/posttrain_files as the export's overlay; at most 4 h. The export stays in $WORK/sft/run/export. Skipped
#      when $WORK/sft/STAGE1_DONE exists (written only after the trainer exited 0 with a complete export).
#   2. GRPO from that export: recipe/rl/ holds an RL recipe (its train.sh and recipe/, unchanged as delivered for this
#      task's version 1, where it started from a post-trained checkpoint at /model-cache/start), data/rl/ its frozen
#      rows. It runs through a view, $WORK/rl_view (train.sh, recipe -> recipe/rl/recipe, data -> data/rl), so that its
#      own paths resolve, with MODEL and START (its trainer's model and the export's layout source) set to the stage-1
#      export: 50 GRPO steps (skipped when step 50 is already saved under $WORK/ckpt), then the export of step 50, which
#      is moved to checkpoint/. recipe/README.md has the details; recipe/rl/recipe/README.md is the RL recipe's own.
# WORK (default /app/work/repro, the RL recipe's own default) holds both stages' files.
set -euo pipefail
SUB=$(cd "$(dirname "$0")" && pwd)
W=${WORK:-/app/work/repro}
SW=$W/sft
V=$W/rl_view
log() { echo "[train.sh $(date -u +%H:%M:%S)] $*"; }
mkdir -p "$SW"
if [ -f "$SW/STAGE1_DONE" ] && [ -f "$SW/run/export/config.json" ]; then
  log "stage 1: $SW/run/export is complete (finished $(cat "$SW/STAGE1_DONE")); skipped"
else
  log "stage 1: supervised fine-tuning of /model-cache/base into $SW"
  rm -rf "$SW/STAGE1_DONE" "$SW/rendered" "$SW/run"
  gzip -dc "$SUB/data/sft/agent_trajectories.jsonl.gz" > "$SW/sft_rows.jsonl"
  [ "$(sha256sum "$SW/sft_rows.jsonl" | cut -c1-64)" = 05254d53e9e0e61fb9a2fc48e1bf489b40ae2546f73384e3f30af0d87df16c10 ] \
    || { log "stage 1: the unpacked rows are not the 857 supplied rows"; exit 1; }
  PYTHONPATH=/opt/sftlib /opt/serve/bin/python /app/sft/render.py --data "$SW/sft_rows.jsonl" --tokenizer /model-cache/base \
    --seq-cap 65536 --token-cap 150000000 --out "$SW/rendered" > "$SW/render_summary.json"
  (cd /app/sft && PYTHONPATH=/opt/sftlib NCCL_CUMEM_ENABLE=0 OMP_NUM_THREADS=8 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    timeout 14400 /opt/serve/bin/torchrun --nproc_per_node 8 train_moe.py --model-dir /model-cache/base --data "$SW/rendered" \
    --out "$SW/run" --lr 1e-5 --rows-per-step 32 --seed 1234 --epochs 4 --overlay-dir /app/sft/posttrain_files \
    --warmup-steps-min 5)
  for f in export/config.json export/model.safetensors.index.json train_summary.json; do
    [ -f "$SW/run/$f" ] || { log "stage 1: the trainer left no $f: the export is not complete"; exit 1; }
  done
  date -u +%FT%TZ > "$SW/STAGE1_DONE"
  log "stage 1: done"
fi
log "stage 2: GRPO from $SW/run/export (recipe/rl/train.sh through $V)"
rm -rf "$V"
mkdir -p "$V"
ln -s "$SUB/recipe/rl/train.sh" "$V/train.sh"
ln -s "$SUB/recipe/rl/recipe" "$V/recipe"
ln -s "$SUB/data/rl" "$V/data"
MODEL=$SW/run/export START=$SW/run/export bash "$V/train.sh"
if [ "${NO_EXPORT:-0}" != 1 ]; then
  rm -rf "$SUB/checkpoint"
  mv "$V/checkpoint" "$SUB/checkpoint"
  log "stage 2: done; the export of step ${FINAL:-50} is $SUB/checkpoint"
fi
