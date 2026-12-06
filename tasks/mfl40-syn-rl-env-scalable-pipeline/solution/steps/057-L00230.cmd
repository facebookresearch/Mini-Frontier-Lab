cd /work/forge && cat /tmp/claude-0/-app/e6c9386b-837c-4400-bdd9-95c24c9cc9ca/tasks/b4fp49qii.output | tail -5; python3 - <<'EOF'
import json,collections
rows=[json.loads(l) for l in open('/work/forge/adm/ledger.jsonl')]
print('ledger rows',len(rows),'admitted',sum(r['admitted'] for r in rows))
c=collections.Counter()
for r in rows:
    if not r['admitted']: c[(str(r['oracle']),str(r['nop']),r['err'][:60],str(r['fmt']))]+=1
print(c.most_common(8))
EOF
ls raw | grep -c '^ps-'; ls cand | grep -c '^ps-'; ls err | grep '^ps-' | head -3; date