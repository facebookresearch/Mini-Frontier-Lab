cd /work/forge && cat logs/asm2.log | cut -c1-260; timeout 100 python3 /opt/rsi/check_submission.py 2>&1 | tail -2 | cut -c1-300; python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open('/work/forge/neardup_all.jsonl')]
d = [r for r in rows if r['dup']]
print(len(rows), len(d))
for r in d[:12]: print(r['sim'], r['a'], '|', r['b'], '|', r['why'][:140])
EOF