date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections,pathlib,json
s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print([(n,l) for (n,h),l in s.items() if any(b=='F' for _,b in l)][:12])
PY
ls /app/output/tasks | wc -l; tail -2 /tmp/lab/logs/sqlvm | cut -c1-135; tail -2 /tmp/lab/logs/bridge-auth | cut -c1-130; tail -2 /tmp/lab/logs/portfix; tail -2 /tmp/lab/logs/jqmod