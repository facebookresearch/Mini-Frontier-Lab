cd /tmp/lab && python3 - <<'PY'
import sample,collections
z=sample.stats();print(collections.Counter(b for l in z.values() for _,b in l)); print([(n,slots) for (n,h),slots in z.items() if any(b in ('S','F') for a,b in slots)][:10])
PY
date -u; head -4 /tmp/lab/raw/machine-tape-table.txt; cat /tmp/lab/cand/ctc-prefix-trace/instruction.md | head -6 | cut -c1-180; tail -n 5 /tmp/lab/logs/pack; docker ps --format '{{.Names}}' | wc -l