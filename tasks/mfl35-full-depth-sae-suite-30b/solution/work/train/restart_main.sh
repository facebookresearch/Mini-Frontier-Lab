#!/bin/bash
# Stop the main run cleanly (final eval + export), back the export up, and restart training from it on 8 GPUs with
# dead-latent resampling.  usage: restart_main.sh RESAMPLE RESAMPLE_PRE [END=1794664800]
RS=$1; RPRE=$2; END=${3:-1794664800}
cd /app/work/train
ps aux | grep "go_final.sh" | grep -v grep | awk '{print $2}' | xargs -r kill
LR=$(python3 - <<'PY'
import json
lr = None
for l in open('/app/work/run_main/log.jsonl'):
    if '"ev": "train"' in l:
        try: lr = json.loads(l)['lr']
        except Exception: pass
print('%.4g' % lr)
PY
)
echo "current lr $LR  $(date -u)"
python3 - <<'PY'
import json
dead = {}
for l in open('/app/work/run_main/log.jsonl'):
    if '"ev": "train"' in l:
        try: r = json.loads(l)
        except Exception: continue
        dead[int(r['sae'])] = r['dead']
caps = {str(L): (0 if L < 8 else int(dead[L] * 1.1) + 20) for L in range(52)}
json.dump(caps, open('/app/work/run_main/resample_caps.json', 'w'))
print('caps', caps)
PY
echo '{"end_time": 1794664800, "stop": true}' > /app/work/run_main/control.json
while kill -0 23531 2>/dev/null; do sleep 2; done
echo "main exited $(date -u)"
n=$(grep -c '"label": "final"' /app/work/run_main/log.jsonl)
echo "final exports logged: $n"
[ "$n" = "52" ] || { echo "FINAL EXPORT INCOMPLETE - stop here"; exit 1; }
sleep 3
(nohup cp -r /app/submission /app/work/pre_rs > /app/work/logs/cp_pre_rs.log 2>&1; echo "backup done $(date -u)" >> /app/work/logs/cp_pre_rs.log) &
LR=$(python3 -c "print('%.4g' % (0.85 * $LR))")
FLOOR=$(python3 -c "print('%.4f' % (1.5e-5 / $LR))")
ps aux | grep 'work /app/work/rs_test' | grep -v grep | awk '{print $2}' | xargs -r kill
for i in $(seq 1 30); do u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 0); [ "$u" -lt 2000 ] && break; sleep 1; done
echo "gpu0 used ${u} MiB"
mkdir -p /app/work/run_main2
nohup python3 trainer_rs.py --gpus 0,1,2,3,4,5,6,7 --split 7,7,7,7,6,6,6,6 --buf 131072 --saes all --lr $LR --fw 0 \
  --warmup 100 --decay_from 0.0 --lr_floor $FLOOR --end_time $END --init_from /app/submission --resample $RS --resample_pre $RPRE --resample_caps /app/work/run_main/resample_caps.json \
  --out /app/submission --work /app/work/run_main2 --export_every 5400 --first_export 3000 --eval_every 1500 \
  --weights fwrows=0.12,fwdocs=0.25,rollouts=0.33,tools=0.27,devtrain=0.03 > /app/work/logs/main2.log 2>&1 &
NP=$!
echo "new main pid $NP lr $LR floor $FLOOR"
echo $NP > /app/work/run_main2/pid
nohup ./go_final2.sh $NP /app/work/run_main2/log.jsonl 1794677400 > /app/work/logs/go_final2.log 2>&1 &
echo "go_final2 armed $(date -u)"
