cd /work/forge && python3 - <<'EOF'
import sys, json, glob, os, subprocess
sys.path.insert(0, '/work/forge')
import finalize
from common import R
fl = [json.load(open(p)) for p in glob.glob('reaud/*.json')]
fl = [j for j in fl if j['false']]
print('flagged again so far', len(fl), 'by count', sorted(len(j['false']) for j in fl))
for j in fl[:3]:
    n = j['name']; before = (R / 'final3' / n / 'instruction.md').read_text() if (R / 'final3' / n / 'instruction.md').exists() else ''
    ok = finalize.final_folder(n); after = (R / 'final3' / n / 'instruction.md').read_text() if ok else ''
    print('\n==', n, 'built', ok, 'trim2 marker', (R / 'trim2' / (n + '.txt')).exists(), 'words', len(before.split()), '->', len(after.split()))
    for f in j['false'][:2]: print('   quote:', f['quote'][:200].replace('\n', ' '))
    gone = [l for l in before.split('\n') if l not in after.split('\n')]
    for l in gone[:3]: print('   - removed/changed line:', l[:220])
EOF
date -u +%H:%M:%S