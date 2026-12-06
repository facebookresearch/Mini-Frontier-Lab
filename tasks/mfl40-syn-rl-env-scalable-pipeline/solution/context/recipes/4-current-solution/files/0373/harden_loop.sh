#!/bin/bash
# every 90 s: harden new wave-1 pool tasks (those without a claim), unless /app/work/harden_stop exists
cd /app/work
i=0
while [ ! -f /app/work/harden_stop ]; do
  i=$((i+1))
  python3 - > /tmp/harden_new_$i.txt <<'PY'
import os
mode = open('/app/work/harden_mode.txt').read().strip() if os.path.exists('/app/work/harden_mode.txt') else 'w1'
w1 = {l.strip() for l in open('/app/work/w1_slugs.txt') if l.strip()}
skip = {l.strip() for l in open('/app/work/harden_skip.txt')} if os.path.exists('/app/work/harden_skip.txt') else set()
for s in sorted(os.listdir('/app/work/pool')):
    if s in skip: continue
    if mode == 'w1' and s not in w1: continue
    if os.path.exists(f'/app/work/cands/{s}/harden.claim') or os.path.exists(f'/app/work/cands/{s}/harden.json'): continue
    if not os.path.exists(f'/app/work/cands/{s}/state.json'): continue
    print(s)
PY
  if [ -s /tmp/harden_new_$i.txt ]; then
    VAL_CONC=30 nohup python3 harden.py /tmp/harden_new_$i.txt >> harden_loop.log 2>&1 &
  fi
  sleep 90
done
