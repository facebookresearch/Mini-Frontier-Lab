#!/usr/bin/env bash
# usage: cell.sh LABEL name:conc ...  -- re-salts each cell copy so runs never share prefix cache with earlier runs
LABEL=$1; shift
OUT=/app/work/results/$LABEL; mkdir -p $OUT
for c in "$@"; do
  name=${c%%:*}; conc=${c##*:}
  salt="${LABEL}_${name}_${conc}_$(date +%s%N)"
  python3 /app/work/bench/make_cells.py /app/work/cells/$name.jsonl.gz /tmp/cell_$$.jsonl.gz "$salt" >/dev/null
  s=$(python3 /app/traffic/replay.py --url http://127.0.0.1:${PORT:-8000} --traffic /tmp/cell_$$.jsonl.gz \
     --concurrency $conc --cell $name --out $OUT/$name.c$conc.jsonl.gz)
  echo "$s" > $OUT/$name.c$conc.summary.json
  python3 - "$s" "$LABEL" <<'PY'
import json,sys
d=json.loads(sys.argv[1]); f=lambda x: "None" if x is None else f"{x:.3f}"
print(f"{sys.argv[2]:10s} {d['cell']:9s} c={d['concurrency']:<4d} req={d['requests']:<4d} fail={d['failed']} makespan={d['makespan_s']:.1f}s tok/s={d['output_tok_per_s']:.1f} ttft50={f(d['ttft_p50_s'])} ttft95={f(d['ttft_p95_s'])} tpot50={f(d['tpot_p50_s'])} tpot95={f(d['tpot_p95_s'])}", flush=True)
PY
done
