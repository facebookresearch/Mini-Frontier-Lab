cd /work/forge && true; tac /tmp/sed_todo.txt > /tmp/sed_todo_rev.txt; (SEDB=1 nohup python3 finalize.py /tmp/sed_todo_rev.txt 45 > logs/specS3.log 2>&1 &); sleep 1; echo "ps lane final: ok=$(grep -c '^PS ' logs/ps1.log) seen=$(awk '{print $2}' logs/ps1.log | sort -u | wc -l) of 484"; ls cand | grep -c '^ps-'; ls cand | grep -vc '^ps-'; ls cand > /tmp/eall5.txt; python3 effrun.py /tmp/eall5.txt 64 > logs/eff5.log 2>&1; python3 - <<'EOF'
import json,glob,os
ok=[];tot=0
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p)); tot+=1
    if 'error' in j: continue
    if j['killed']>=20 and j['covered']/max(1,j['lines'])>=0.9: ok.append((j['killed'],j['name']))
ok.sort(reverse=True)
ps=[n for k,n in ok if n.startswith('ps-')]
print('probed',tot,'eff pass',len(ok),'ps',len(ps),'sed',len(ok)-len(ps))
old=set(open('/tmp/ps_todo.txt').read().split())
new=[n for n in ps if n not in old and not os.path.exists(f'/work/forge/spec/{n}.json')]
open('/tmp/ps_todo2.txt','w').write('\n'.join(new)+'\n'); print('new ps todo',len(new))
EOF
date