cd /work/forge; grep -n "4b\|parts" mkreport.py | head -12; python3 - <<'EOF'
import json, glob, collections
c = collections.Counter()
for p in glob.glob('/work/forge/reaud/*.json'):
    j = json.load(open(p)); c['flagged again' if j['false'] else 'clean'] += 1
print('reaud', dict(c))
c = collections.Counter(open(p).read().strip() for p in glob.glob('/work/forge/lastfix/*.txt')); print('lastfix', dict(c))
EOF
tail -n 2 logs/asm4.log; date -u +%H:%M:%S