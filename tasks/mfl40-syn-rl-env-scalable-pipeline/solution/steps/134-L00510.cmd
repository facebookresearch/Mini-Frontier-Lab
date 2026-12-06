cd /work/forge && grep -c "^SPEC " logs/spec2.log; P1=$(pgrep -f "finalize.py /tmp/spec2.txt" | head -1); P2=$(pgrep -f "finalize.py /tmp/spec4.txt" | head -1); echo "$P1 $P2"; true; sleep 1; python3 - <<'EOF'
import json,glob,os
ok=[]
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p))
    if 'error' in j: continue
    if j['killed']>=20 and j['covered']/max(1,j['lines'])>=0.9: ok.append((j['killed'],j['name']))
ok.sort(reverse=True)
todo=[n for k,n in ok if not os.path.exists(f'/work/forge/spec/{n}.json')]
ps=[n for n in todo if n.startswith('ps-')]; sed=[n for n in todo if not n.startswith('ps-')]
open('/tmp/ps_todo.txt','w').write('\n'.join(ps)+'\n'); open('/tmp/sed_todo.txt','w').write('\n'.join(sed)+'\n')
print('todo ps',len(ps),'sed',len(sed),'spec done',len(glob.glob('/work/forge/spec/*.json')))
EOF
(nohup python3 finalize.py /tmp/ps_todo.txt 100 > logs/specP1.log 2>&1 &); (SEDB=1 nohup python3 finalize.py /tmp/sed_todo.txt 110 > logs/specS1.log 2>&1 &); (nohup python3 repair.py 40 3 > logs/repair1.log 2>&1 &); sleep 2; ps aux | grep -E "finalize.py|repair.py|pslane" | grep -v grep | awk '{print $2,$12,$13,$14,$15}'; date