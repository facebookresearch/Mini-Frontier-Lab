cd /work/forge && true; sleep 1; python3 - <<'EOF'
import json,glob,random
ok=[]
for p in glob.glob('/work/forge/eff/*.json'):
    j=json.load(open(p))
    if 'error' in j: continue
    if j['killed']>=20 and j['covered']/max(1,j['lines'])>=0.9: ok.append((j['killed'],j['name']))
ok.sort(reverse=True)
ps=[n for k,n in ok if n.startswith('ps-')]; sed=[n for k,n in ok if not n.startswith('ps-')]
# interleave so both families progress
out=[]; i=j=0
while i<len(ps) or j<len(sed):
    if j<len(sed): out.append(sed[j]); j+=1
    if j<len(sed): out.append(sed[j]); j+=1
    if i<len(ps): out.append(ps[i]); i+=1
open('/tmp/spec2.txt','w').write('\n'.join(out)+'\n'); print(len(ps),len(sed),len(out))
# PS sample: 8 tasks across killed range
pk=[(k,n) for k,n in ok if n.startswith('ps-')]; pk.sort()
idx=[int(x*(len(pk)-1)/7) for x in range(8)]
sel=[pk[i] for i in idx]; print(sel)
open('/work/forge/samp/l2.txt','w').write('\n'.join(n for k,n in sel)+'\n')
EOF
sed -i 's/budget=2500/budget=2000/' finalize.py; grep -c "budget=2000" finalize.py; (nohup python3 finalize.py /tmp/spec2.txt 150 > logs/spec2.log 2>&1 &); rm -rf samp/t2; mkdir -p samp/t2; for n in $(cat samp/l2.txt); do cp -r cand/$n samp/t2/; done; ls samp/t2 | wc -l; (nohup bash /app/harness/sample.sh samp/t2 samp/l2.txt 2 samp/s2 16 > logs/s2.log 2>&1 &); sleep 2; date