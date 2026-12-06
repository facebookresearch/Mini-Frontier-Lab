cd /tmp/lab && python3 - <<'PY'
import sample,collections
s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print([(n,l) for(n,h),l in s.items() if any(b=='F' for _,b in l)][:12])
PY
tail -2 /tmp/lab/logs/sqlvm | cut -c1-180; tail -3 /tmp/lab/logs/confirm | cut -c1-180; ls /tmp/lab/modules/*/ok 2>/dev/null | wc -l; ls /tmp/lab/qa | wc -l