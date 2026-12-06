cd /work/forge && python3 - <<'EOF'
import json
n = 'cross-reference-alias-chain'
j = json.load(open(f'spec/{n}.json'))
print(j.get('method'), j['hist'], len(j['false']), j.get('repaired'))
for f in j['false']: print(' Q:', str(f.get('quote'))[:200], '| WHY:', str(f.get('why') or f.get('reason'))[:260])
t = open(f'final3/{n}/instruction.md').read()
print(t[:t.index('## Deliverable')][:2600])
EOF
sed -n 40,80p final3/cross-reference-alias-chain/environment/work/model.py | cut -c1-150