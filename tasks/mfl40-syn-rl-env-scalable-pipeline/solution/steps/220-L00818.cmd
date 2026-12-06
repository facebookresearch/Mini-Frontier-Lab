cd /work/forge && python3 - <<'EOF'
import json
rows = [json.loads(l) for l in open('neardup_all.jsonl')]
print(len(rows), sum(r['dup'] for r in rows))
rows.sort(key=lambda r: -r['sim'][0])
for r in rows[:14]: print(r['sim'], r['a'], '|', r['b'], '|', r['dup'], '|', r['why'][:150])
EOF
grep -n "^SYS" -A 6 neardup.py | cut -c1-700