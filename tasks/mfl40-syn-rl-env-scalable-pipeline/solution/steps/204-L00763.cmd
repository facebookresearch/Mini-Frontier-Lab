cd /work/forge && sleep 75; date -u +%H:%M:%S; cat logs/wj1.log logs/wj2.log logs/wj1t.log 2>/dev/null | cut -c1-200; for f in wj/*.json; do python3 - "$f" <<'EOF'
import json,sys
j=json.load(open(sys.argv[1]))
print('---', sys.argv[1].split('/')[-1], j['verdict'])
for i in j['issues'][:4]: print('   ', i.get('kind'), '|', str(i.get('detail'))[:420], '|', str(i.get('evidence'))[:160])
EOF
done; tail -2 logs/asm2.log | cut -c1-200