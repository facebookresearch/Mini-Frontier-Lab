#!/bin/bash
# One-screen summary of the endgame measurements (science probes, dev fast evals, smoke test).
cd /workspace; E=eval/final; L=logs/final; mkdir -p tmp
cat logs/endgame.log 2>/dev/null | tail -14
echo "== science probes (agreement with the base model's own key, 947 held-out items); epoch-1 baselines: single 0.866, deep 0.860"
for p in probe_single probe_deep probe_deep_T0706; do
  [ -f $E/$p.jsonl ] && echo "$p: $(python3 bin/build_sci_rows.py $E/$p.jsonl tmp/$p.rows.jsonl 2>&1 | grep '^all' | cut -c1-300)"
done
echo "== dev fast evals"
for d in deep_T060 deep_T0706 single_T060; do
  if [ -f $E/$d/GRADE.json ]; then python3 -c "
import json; g=json.load(open('$E/$d/GRADE.json')); c=g['caps']['16384']
print('$d: samples',g['samples'],'acc',c['accuracy'],'forced_share',c['forced_share'],'mean_tokens',c['mean_tokens'],'by_kind',c['accuracy_by_kind'],'wall',g['wall_seconds'])"
  else echo "$d: running, phase1 rows $(wc -l < $E/$d/phase1.jsonl 2>/dev/null)"; fi
done
if [ -f $E/deep_T060/GRADE.json ] && [ -f $E/deep_T0706/GRADE.json ]; then
  X=""; [ -f $E/single_T060/GRADE.json ] && X=$E/single_T060
  python3 bin/compare.py $E/deep_T060 $E/deep_T0706 $X | tail -2
fi
echo "== smoke"; tail -3 $L/smoke.log 2>/dev/null | cut -c1-600
