rg -n 'Executor|workers|sleep|signal.alarm' /app/harness/shared_harness/runner.py | tail -14; wc -l /tmp/lab/logs/sample; ls /tmp/lab/studies/*/out/run/*/result.json | wc -l; cat /sys/fs/cgroup/pids.current; ls /tmp/lab/err | wc -l; cat /tmp/lab/logs/manual | head -6; cd /tmp/lab && python3 - <<'PY'
import sample,collections
s=sample.stats();print(collections.Counter(b for l in s.values() for _,b in l));print([n for (n,h),l in s.items() if any(b=='F' for _,b in l)][:12])
PY