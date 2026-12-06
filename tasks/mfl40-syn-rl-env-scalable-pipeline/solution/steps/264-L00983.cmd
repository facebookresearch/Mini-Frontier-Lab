cd /work/forge && python3 - <<'EOF'
import json, glob, os, collections
c = collections.Counter(); rows = []
for p in sorted(glob.glob('wj/*.think.json')):
    j = json.load(open(p)); n = j['name']; fam = 'ps' if n.startswith('ps-') else 'sed'
    cat = open('fincat/%s.txt' % n).read().strip() if os.path.exists('fincat/%s.txt' % n) else '?'
    v = j.get('verdict'); c[(fam, cat, v, j.get('root'))] += 1
    rows.append((fam, cat, v, n, j.get('root'), [str(i)[:260] for i in (j.get('issues') or [])][:3]))
for k, v in sorted(c.items()): print(k, v)
for r in rows:
    if r[2] != 'pass': print('\n', r[0], r[1], r[2], r[3], r[4]); [print('   -', i) for i in r[5]]
EOF
ls reaud | wc -l; date -u +%H:%M:%S; tail -n 2 logs/asm4.log