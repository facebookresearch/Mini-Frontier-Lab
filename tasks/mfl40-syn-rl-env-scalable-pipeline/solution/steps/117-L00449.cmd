cd /work/forge && python3 - <<'EOF'
import json,glob
for p in sorted(glob.glob('/work/forge/spec/*.json')):
    j=json.load(open(p))
    if j['degenerate']:
        e=json.load(open('/work/forge/eff/'+j['name']+'.json'))
        print(j['name'], 'hist',j['hist'], 'eff', e['lines'],e['covered'],e['mutants'],e['killed'])
        print('   WHY:', j['why'][:400])
        for f in j['false'][:2]: print('   FALSE:', f['quote'][:160], '||', f['why'][:260])
EOF