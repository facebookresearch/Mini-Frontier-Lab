cd /work/forge && ls cand > /tmp/eall2.txt && python3 effrun.py /tmp/eall2.txt 64 > logs/eff2.log 2>&1; python3 - <<'EOF'
import json,glob
ok=[];n=0
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p)); n+=1
    if 'error' in j: continue
    if j['killed']>=20 and j['covered']/max(1,j['lines'])>=0.9: ok.append(j['name'])
old=set(open('/tmp/spec2.txt').read().split())
new=[x for x in ok if x not in old]
print('probed',n,'pass',len(ok),'ps',sum(1 for x in ok if x.startswith('ps-')),'new pass',len(new))
open('/tmp/spec3.txt','w').write('\n'.join(new)+'\n')
EOF
grep -c "^SPEC " logs/spec2.log; grep "^SPEC" logs/spec2.log | head; date