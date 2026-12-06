#!/bin/bash
# Final assembly steps after the KL finetune.  usage: finish.sh dry|apply|rescale|verify|check|ls
cd /app/work/train
case "$1" in
  dry)    python3 assemble_final.py --ft /app/work/klft/final --sub /app/submission --bak /app/work/final_base --apply 0 2>&1 | tee /app/work/logs/assemble_dry.log | tail -62 ;;
  apply)  # reflink copy of the finetuned exports first (the assembly moves them into the submission and the rescale rewrites them)
          [ -e /app/work/klft/final_bak ] || cp -r --reflink=auto /app/work/klft/final /app/work/klft/final_bak
          python3 assemble_final.py --ft /app/work/klft/final --sub /app/submission --bak /app/work/final_base --apply 1 2>&1 | tee /app/work/logs/assemble_apply.log | tail -8 ;;
  rescale) ./rescale_all.sh 1 /app/submission rescale_final 2>&1 | tail -6 ;;      # one scalar per layer, c = mean decoder row norm, so decoder rows get mean norm 1 (after apply, before dedup)
  verify) # admission-style self-check of all 52 exported layers, 4 GPUs in parallel
          for i in 0 1 2 3; do
            LS=$(python3 -c "print(','.join(str(l) for l in range(52) if l % 4 == $i))")
            python3 verify_export.py --sub /app/submission --layers $LS --gpu $((i + 1)) --out /app/work/logs/verify_final_$i.json > /app/work/logs/verify_final_$i.log 2>&1 &
          done; wait
          python3 - <<'PY'
import json
res = {}
for i in range(4):
    res.update(json.load(open(f'/app/work/logs/verify_final_{i}.json')))
w = lambda k, f: f(r[k] for r in res.values())
print('layers', len(res), 'min overlap', w('overlap', min), 'max rel_recon', w('rel_recon', max), 'min overlap_bf16', w('overlap_bf16', min),
      'max dup99', w('dup99', max), 'max dup95', w('dup95', max), 'max l0', w('l0', max), 'modes', sorted(set(r['mode'] for r in res.values())))
print('max share of rows with a neighbour above 0.9 / 0.8 / 0.7:', w('dup90', max), w('dup80', max), w('dup70', max), '| largest cosine', round(w('max_cos', max), 4),
      '| decoder row norm min / mean range / max: %.4f / %.5f-%.5f / %.4f' % (w('dec_norm_min', min), w('dec_norm', min), w('dec_norm', max), w('dec_norm_max', max)))
json.dump(res, open('/app/work/logs/verify_final.json', 'w'))
PY
          ;;
  check)  python3 /opt/rsi/check_submission.py 2>&1 | tail -15 ;;
  ls)     echo "files not 644: $(find /app/submission -type f ! -perm 644 | wc -l); dirs not 755: $(find /app/submission -mindepth 1 -type d ! -perm 755 | wc -l); files: $(find /app/submission -type f | wc -l) (expect 156)"; ls /app/submission | wc -l; ls /app/submission | grep -v "^layer_[0-9][0-9]$" ; ls /app/submission/public_codes | wc -l; ls -a /app/submission | grep "^\.[a-z_]" ; du -sh /app/submission ;;
esac
