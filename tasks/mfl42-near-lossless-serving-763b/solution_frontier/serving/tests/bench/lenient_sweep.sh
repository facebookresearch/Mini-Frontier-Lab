#!/usr/bin/env bash
# usage: lenient_sweep.sh LABEL cell:conc c1 c2 ...
LABEL=$1; CELL=$2; shift 2
name=${CELL%%:*}; conc=${CELL##*:}
OUT=/app/work/results/$LABEL; mkdir -p $OUT
for c in "$@"; do
  echo $c > /tmp/dsv41_lenient; sleep 3
  python3 /app/work/bench/make_cells.py /app/work/cells/$name.jsonl.gz /tmp/sweep_$name.jsonl.gz "sw$c$RANDOM" --nosalt >/dev/null 2>&1
  # re-salt so each run misses the prefix cache
  python3 /app/work/bench/make_cells.py /app/work/cells/$name.jsonl.gz /tmp/sweep_$name.jsonl.gz "sw${c}_$(date +%s)" >/dev/null
  cp /tmp/sweep_$name.jsonl.gz $OUT/traffic_${name}_c$c.jsonl.gz
  s=$(python3 /app/traffic/replay.py --url http://127.0.0.1:8000 --traffic /tmp/sweep_$name.jsonl.gz --concurrency $conc --cell ${name}_c$c --out $OUT/${name}_c$c.jsonl.gz)
  echo "c=$c $s"
done
echo 1.0 > /tmp/dsv41_lenient
