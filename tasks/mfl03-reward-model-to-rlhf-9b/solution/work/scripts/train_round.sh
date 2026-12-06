#!/bin/bash
# ref log-probs + DPO + pack + eval for round R. usage: [DPO_COMMON="..."] train_round.sh R INIT_DIR LR BETA [extra dpo train args]
set -e
R=$1; INIT=$2; LR=$3; BETA=$4; shift 4
W=/app/work; D=$W/data; S=$W/scripts
cd $W
echo "[$(date +%T)] ref"
torchrun --nproc_per_node 8 --master_port 29600 $S/train_dpo.py --mode ref --init $INIT --pairs $D/r${R}_pairs.jsonl --ref_out $D/r${R}_ref.json ${DPO_COMMON:-}
echo "[$(date +%T)] train"
torchrun --nproc_per_node 8 --master_port 29601 $S/train_dpo.py --mode train --init $INIT --pairs $D/r${R}_pairs.jsonl --ref_in $D/r${R}_ref.json \
  --out $W/ckpt/pol_r${R} --lr $LR --beta $BETA ${DPO_COMMON:-} "$@"
echo "[$(date +%T)] pack"
bash $S/pack_full.sh $W/ckpt/pol_r${R} $W/ckpt/pol_r${R}_full
echo "[$(date +%T)] eval"
bash $S/eval.sh $W/ckpt/pol_r${R}_full r${R}
echo "[$(date +%T)] done"
