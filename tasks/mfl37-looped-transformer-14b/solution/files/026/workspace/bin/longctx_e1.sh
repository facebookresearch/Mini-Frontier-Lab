#!/bin/bash
cd /workspace; E=/workspace/eval/final; L=/workspace/logs/final
for arm in deep single; do
  if [ $arm = deep ]; then M=/dev/shm/unroll_e1; else M=/workspace/runs/A/training/checkpoint-000080/hf; fi
  D=$L/lc_e1_$arm; rm -rf $D
  nohup python3 bin/serve.py $M $D 0 8820 16974 24 > $L/lc_e1_${arm}_serve.log 2>&1 &
  SP=$!
  for i in $(seq 1 300); do [ -f $D/READY ] && break; kill -0 $SP 2>/dev/null || break; sleep 3; done
  if [ -f $D/READY ]; then python3 bin/longctx_probe.py $E/longctx_e1_$arm.jsonl 8820 100 20 > $L/longctx_e1_$arm.log 2>&1; fi
  python3 bin/stop_servers.py $D; sleep 8
done
