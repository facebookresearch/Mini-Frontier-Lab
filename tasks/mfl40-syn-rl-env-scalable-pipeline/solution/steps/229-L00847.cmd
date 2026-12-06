cd /work/forge && python3 - <<'EOF'
import json, glob
for p in sorted(glob.glob('wj/*.json')):
    j = json.load(open(p))
    if j['root'] != 'final': continue
    print('---', p.split('/')[-1], j['verdict'], len(j['issues']))
    for i in j['issues'][:7]: print('   ', i.get('kind'), '|', str(i.get('detail'))[:230].replace('\n', ' '))
EOF