#!/bin/bash
# eval a policy on held-out arena prompts + IF-lite: generation (t=0.7/top_p 0.8/top_k 20 and greedy), RM scores, stats vs base
set -e
POL=$1; TAG=$2; W=/app/work; D=$W/data; S=$W/scripts
bash $S/gen_all.sh $POL $D/eval_inputs.jsonl $D/eval_${TAG}.jsonl 1 --max_tokens 8192 --max_model_len 12288
python3 $S/score_gen.py --rm /app/submission/reward_model --prompts $D/eval_inputs.jsonl --gen $D/eval_${TAG}.jsonl --out $D/eval_${TAG}_scores.json
if [ "$TAG" != "base" ]; then
  python3 $S/analyze_eval.py $D/eval_${TAG}.jsonl $D/eval_${TAG}_scores.json $D/eval_base.jsonl $D/eval_base_scores.json | tee $D/eval_${TAG}_summary.json
else
  python3 $S/analyze_eval.py $D/eval_${TAG}.jsonl $D/eval_${TAG}_scores.json | tee $D/eval_${TAG}_summary.json
fi
