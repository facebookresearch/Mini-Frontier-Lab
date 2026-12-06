#!/usr/bin/env bash
# usage: run_cells.sh LABEL cell1 cell2 ...   where cell = name:conc  (file /app/work/cells/<name>.jsonl.gz)
LABEL=$1; shift
OUT=/app/work/results/$LABEL; mkdir -p $OUT
for c in "$@"; do
  name=${c%%:*}; conc=${c##*:}
  echo "=== $LABEL $name c=$conc $(date +%T)"
  python3 /app/traffic/replay.py --url http://127.0.0.1:${PORT:-8000} --traffic /app/work/cells/$name.jsonl.gz \
     --concurrency $conc --cell $name --out $OUT/$name.c$conc.jsonl.gz | tee $OUT/$name.c$conc.summary.json
done
