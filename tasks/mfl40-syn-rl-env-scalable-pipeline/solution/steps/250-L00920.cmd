cd /work/forge && cat logs/wj1t.log | cut -c1-140; python3 - <<'EOF'
import json, glob
for p in sorted(glob.glob('/work/forge/wj/*.think.json')):
    j = json.load(open(p))
    print('---', p.split('/')[-1], j['verdict'], len(j['issues']))
    for i in j['issues'][:5]: print('   ', i.get('kind'), '|', str(i.get('detail'))[:420].replace('\n', ' '), '|', str(i.get('evidence'))[:120])
EOF