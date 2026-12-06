cd /work/forge && python3 - <<'EOF'
import json
n = 'cross-reference-alias-chain'
j = json.load(open(f'spec/{n}.json'))
print(j['method'], j['hist'], len(j['false']))
for f in j['false']: print(' Q:', f.get('quote')[:200], '| WHY:', str(f.get('why') or f.get('reason'))[:200])
t = open(f'final3/{n}/instruction.md').read()
print(t[:t.index('## Deliverable')][:2500])
EOF
grep -n "UNRESOLVED" final3/cross-reference-alias-chain/environment/work/model.py | cut -c1-160 | head