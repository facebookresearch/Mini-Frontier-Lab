date -u; cd /tmp/lab && python3 - <<'PY'
import sample,collections
s=sample.stats();print([(n,l) for (n,h),l in s.items() if any(b=='F' for _,b in l)][:10]);print(collections.Counter(b for l in s.values() for _,b in l))
PY
tail -2 /tmp/lab/logs/manual | cut -c1-120; cat /tmp/lab/logs/field | tail -2 | cut -c1-195; tail -2 /tmp/lab/logs/jqmod; tail -2 /tmp/lab/logs/psmod