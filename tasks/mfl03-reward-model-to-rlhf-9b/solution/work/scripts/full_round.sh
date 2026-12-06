#!/bin/bash
# full round: gen (8 GPUs) -> RM score -> pairs -> ref -> DPO -> pack -> eval
# usage: full_round.sh R GEN_POLICY_FULL_DIR INIT_DIR LR BETA [extra dpo args]
set -e
R=$1; GENPOL=$2; INIT=$3; LR=$4; BETA=$5; shift 5
W=/app/work; D=$W/data; S=$W/scripts
cd $W
echo "[$(date +%T)] gen"
if [ ! -s $D/r${R}_gen.jsonl ]; then
  bash $S/gen_all.sh $GENPOL $D/r${R}_prompts.jsonl $D/r${R}_gen.jsonl 8 --save_ids 1 ${GENARGS:---temp 0.8 --top_p 0.95} --max_tokens 4096 --max_model_len 8192 --max_num_seqs 512
fi
echo "[$(date +%T)] score"
if [ ! -s $D/r${R}_scores.json ]; then
  python3 $S/score_gen.py --rm /app/submission/reward_model --prompts $D/r${R}_prompts.jsonl --gen $D/r${R}_gen.jsonl --out $D/r${R}_scores.json
fi
echo "[$(date +%T)] pairs"
python3 $S/make_pairs.py --prompts $D/r${R}_prompts.jsonl --gen $D/r${R}_gen.jsonl --scores $D/r${R}_scores.json --out $D/r${R}_pairs.jsonl ${PAIRARGS:-}
bash $S/train_round.sh $R $INIT $LR $BETA "$@"
