#!/usr/bin/env bash
# record_extras.sh R LLL  (LLL = lam x 100 of the delivered cell, e.g. 150)
# Panels for the record, queued after the decision at priorities 8 and 9; nothing here can change the decision
# (the candidates get names outside the prefix that final.py reads).
#   single replicas of round R: one AIME job (30 x 16) and one dev job (256 x 2) each, cap 8,192
#   the delivered candidate at the grader's cap: 2 AIME jobs of 30 x 16 at 20,480
cd /app/work; source tools/env.sh
R=$1; L=$2
for x in a b c; do ln -f run-$x/states/actor-$(printf %04d "$R").safetensors cands/single-$x.safetensors; done
ln -f cands/f-l$L-s100.safetensors cands/delivered.safetensors
python3 tools/sub.py 8 aime24 16 cands/single-a.safetensors cands/single-b.safetensors cands/single-c.safetensors --length 8192
python3 tools/sub.py 8 dev 2 cands/single-a.safetensors cands/single-b.safetensors cands/single-c.safetensors --length 8192
python3 tools/sub.py 9 aime24 16 cands/delivered.safetensors --reps 2 --length 20480
