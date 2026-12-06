#!/bin/bash
# wait for the phase-1 worker on each GPU to exit, then start phase 2 there
for g in 0 1 2 3 4; do
  (
    while pgrep -f "worker.py --gpu $g " > /dev/null; do sleep 5; done
    sleep 5
    nohup python3 worker2.py --gpu $g --inp items/p2_g$g.jsonl --out /app/work/data/p2/p2_g$g.jsonl --conc 512 --max_num_seqs 512 --seed $((10+g)) --deadline 1794644700 > /app/work/logs/gen_p2_g$g.log 2>&1
  ) &
done
wait
