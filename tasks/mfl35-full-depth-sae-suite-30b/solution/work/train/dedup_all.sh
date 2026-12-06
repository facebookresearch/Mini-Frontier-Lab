#!/bin/bash
# Decoder spread on a whole submission directory, 8 processes.  Encoder, biases and public codes are not touched.
# usage: dedup_all.sh TAU TARGET [SUB=/app/submission] [BAK=/app/work/final_base_dedup] [TAG=dedup_final] [GPUS="0 1 2 3 4 5 6 7"] [LAYERS="0..51"]
TAU=$1; TGT=$2; SUB=${3:-/app/submission}; BAK=${4:-/app/work/final_base_dedup}; TAG=${5:-dedup_final}; GPUS=${6:-"0 1 2 3 4 5 6 7"}
LAYERS=${7:-$(seq -s ' ' 0 51)}
if [ -z "$TAU" ] || [ -z "$TGT" ]; then echo "usage: dedup_all.sh TAU TARGET ..."; exit 1; fi
cd /app/work/train
NG=$(echo $GPUS | wc -w); i=0
for g in $GPUS; do
  LS=$(python3 -c "ls='$LAYERS'.split(); print(','.join(l for n, l in enumerate(ls) if n % $NG == $i))")
  if [ -n "$LS" ]; then
    python3 dedup.py --sub $SUB --layers $LS --gpu $g --tau $TAU --target $TGT --fix 1 --max_iter 60 --bak $BAK --out /app/work/logs/${TAG}_$g.json > /app/work/logs/${TAG}_$g.log 2>&1 &
  fi
  i=$((i + 1))
done
wait
echo "{\"tau\": $TAU, \"target\": $TGT}" > /app/work/logs/${TAG}_meta.json
python3 - <<PY
import json, glob
res = {}
for p in sorted(glob.glob('/app/work/logs/${TAG}_[0-9]*.json')):
    res.update({int(k): v for k, v in json.load(open(p)).items()})
ths = ['0.7', '0.8', '0.9', '0.95', '0.99']
aft = lambda L, t: res[L].get('frac_after', res[L]['frac'])[t]
print('layers', len(res), sorted(res) == sorted(int(x) for x in '$LAYERS'.split()), '| rows moved total', sum(r.get('fixed_rows', 0) for r in res.values()),
      'max', max(r.get('fixed_rows', 0) for r in res.values()), '| max sweeps', max(r.get('sweeps', 0) for r in res.values()),
      '| min cos to orig', min(r.get('min_cos_to_orig', 1.0) for r in res.values()))
print('before: ' + '; '.join(f"{t}: max {100 * max(r['frac'][t] for r in res.values()):.3f}% / {sum(r['frac'][t] > 0.001 for r in res.values())} layers > 0.1%" for t in ths))
print('after : ' + '; '.join(f"{t}: max {100 * max(aft(L, t) for L in res):.4f}% / {sum(aft(L, t) > 0.001 for L in res)} layers > 0.1%" for t in ths))
left = [L for L in res if aft(L, str($TAU)) > 0] if str($TAU) in ths else []
print('layers with rows left above tau:', left)
PY
echo "leftover tmp dirs:"; ls -ad $SUB/.tmp* $SUB/*tmp* 2>/dev/null
grep -l "Traceback" /app/work/logs/${TAG}_*.log 2>/dev/null
