#!/bin/bash
# rescale.py (decoder rows to unit mean norm, one scalar per layer) over a whole submission directory with 8 CPU processes.  usage: rescale_all.sh APPLY(0|1) [SUB=/app/submission] [TAG=rescale_final] [LAYERS="0..51"]
AP=${1:-0}; SUB=${2:-/app/submission}; TAG=${3:-rescale_final}; LAYERS=${4:-$(seq -s ' ' 0 51)}
cd /app/work/train
for i in 0 1 2 3 4 5 6 7; do
  LS=$(python3 -c "ls='$LAYERS'.split(); print(','.join(l for n, l in enumerate(ls) if n % 8 == $i))")
  [ -n "$LS" ] && CUDA_VISIBLE_DEVICES="" python3 rescale.py --sub $SUB --layers $LS --apply $AP --threads 16 --out /app/work/logs/${TAG}_$i.json > /app/work/logs/${TAG}_$i.log 2>&1 &
done
wait
python3 - <<PY
import json, glob
res = {}
for p in sorted(glob.glob('/app/work/logs/${TAG}_[0-9].json')):
    res.update({int(k): v for k, v in json.load(open(p)).items()})
want = sorted(int(x) for x in '$LAYERS'.split())
done = [L for L in res if res[L].get('done')]; noop = [L for L in res if res[L].get('note')]
bad = sorted(L for L in res if not res[L].get('note') and not res[L].get('ok'))
print('layers', len(res), sorted(res) == want, '| rescaled now', len(done), '| already at norm 1', len(noop), '| check FAILED (left untouched)', bad)
ex = [r for r in res.values() if 'ok' in r]
if ex:
    print('c %.2f-%.2f' % (min(r['c'] for r in ex), max(r['c'] for r in ex)), '| layers with identical active sets', sum(r['tokens_changed'] == 0 for r in ex), '| public codes found already scaled', sum(bool(r.get('pc_already_scaled')) for r in ex),
          '| min overlap new/old %.6f' % min(r['overlap_new_old'] for r in ex), '| max tokens changed', max(r['tokens_changed'] for r in ex),
          '| max rec_rel %.2e' % max(r['rec_rel'] for r in ex), '| max val_rel %.2e' % max(r['val_rel'] for r in ex),
          '| min pub overlap %.6f' % min(r['pub_overlap'] for r in ex), '| max pub rel_recon %.2e' % max(r['pub_rel_recon'] for r in ex),
          '| norm after min/max %.5f %.5f' % (min(r['norm_after'][0] for r in ex), max(r['norm_after'][2] for r in ex)))
json.dump({str(k): v for k, v in res.items()}, open('/app/work/logs/${TAG}.json', 'w'))
PY
echo "leftover tmp files:"; ls $SUB/layer_*/*.rs_tmp $SUB/public_codes/*.rs_tmp 2>/dev/null
grep -l -E "Traceback|Error" /app/work/logs/${TAG}_[0-9].log 2>/dev/null
exit 0
