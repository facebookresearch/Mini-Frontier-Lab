#!/bin/bash
# One-screen summary of the endgame measurements.  usage: report2.sh [probes|dev|all]
cd /workspace; E=eval/final; L=logs/final; W=${1:-all}
tail -${TAILN:-14} logs/endgame2.log 2>/dev/null
if [ "$W" != "dev" ]; then
  echo "== science probes: agreement with the base model's own key, held-out base-model items (first arm is the reference for paired differences)"
  A=$(for p in probe_single probe_deep probe_e1_single probe_e1_deep; do [ -s $E/$p.jsonl ] && echo $E/$p.jsonl; done)
  [ -n "$A" ] && python3 bin/probe_compare.py $A 2>&1 | grep -v -i "warn"
fi
if [ "$W" != "probes" ]; then
  echo "== dev fast evals (stock vLLM, grader decoding and grader; deep = every token two passes, single = one pass)"
  python3 - <<'PY'
import json, os, math, collections
E='/workspace/eval/final'; per={}
for d in ('deep','single'):
    g=f'{E}/{d}/GRADE.json'
    if not os.path.exists(g):
        p=f'{E}/{d}/phase1.jsonl'; print(d, 'running; phase1 rows', sum(1 for _ in open(p)) if os.path.exists(p) else 0); continue
    G=json.load(open(g)); c=G['caps']['16384']
    print(d, 'samples', G['samples'], 'accuracy', c['accuracy'], 'by_slice', c.get('by_slice'), 'forced_share', c.get('forced_share'), 'mean_tokens', c.get('mean_tokens'),
          'by_kind', c.get('accuracy_by_kind'), 'errors', G.get('errors_phase1'), 'wall', G.get('wall_seconds'))
    dr=json.load(open(f'{E}/{d}/per_draw_cap16384.json')); s=collections.defaultdict(list)
    for k,v in dr.items(): s[k.split('#')[1]].append(v['ok'])
    print('   per sample:', {k: round(100*sum(v)/len(v),2) for k,v in sorted(s.items())}, 'draws', {k: len(v) for k,v in sorted(s.items())})
    per[d]=json.load(open(f'{E}/{d}/per_item_cap16384.json'))
if len(per)==2:
    items=[i for i in per['deep'] if i in per['single']]
    diff=[sum(per['deep'][i])/len(per['deep'][i]) - sum(per['single'][i])/len(per['single'][i]) for i in items]
    m=sum(diff)/len(diff); sd=math.sqrt(sum((x-m)**2 for x in diff)/(len(diff)-1))
    print(f'deep minus single: {100*m:+.2f} points, paired SE over {len(items)} items {100*sd/math.sqrt(len(items)):.2f}')
PY
  [ -f $E/deep/per_draw_cap16384.json ] && python3 bin/analyze_draws.py $E/deep 2>&1 | head -14
  echo "== smoke test: $(tail -2 $L/smoke.log 2>/dev/null | cut -c1-300)"
fi
