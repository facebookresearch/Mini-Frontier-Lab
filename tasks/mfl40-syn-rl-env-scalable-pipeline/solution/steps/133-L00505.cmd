cd /work/forge && ls cand > /tmp/eall3.txt && python3 effrun.py /tmp/eall3.txt 64 > logs/eff3.log 2>&1; python3 - <<'EOF'
import json,glob,os
ok=[]
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p))
    if 'error' in j: continue
    if j['killed']>=20 and j['covered']/max(1,j['lines'])>=0.9: ok.append((j['killed'],j['name']))
ok.sort(reverse=True)
print('eff pass', len(ok), 'ps', sum(1 for k,n in ok if n.startswith('ps-')), 'of probed', len(glob.glob('/work/forge/eff/*.json')))
EOF
grep -c "^SPEC " logs/spec2.log; grep -c "^SPECERR" logs/spec2.log; date