#!/bin/bash
cd /tmp/forge
while [ ! -f ctl/selloop_stop ]; do
  timeout 120 python3 select.py --top 800 --n 400 --thr 0.24 --k 5 > logs/select_loop.tmp 2>&1 && mv logs/select_loop.tmp logs/select_loop.log
  sleep 40
done
