cd /work/forge && python3 - <<'EOF'
import json,os,glob,random
R='/work/forge'
adm=open(R+'/adm/final_admitted.txt').read().split() if os.path.exists(R+'/adm/final_admitted.txt') else []
led=set()
for l in open(R+'/adm/ledger.jsonl'):
    j=json.loads(l)
    if j['admitted']: led.add(j['name'])
fin=[n for n in os.listdir(R+'/final') if n in led]
def k(n): return json.load(open(f'{R}/eff/{n}.json'))['killed']
def method(n):
    j=json.load(open(f'{R}/spec/{n}.json')); return j.get('method','A'), len(j['false'])
sed=[(k(n),n) for n in fin if not n.startswith('ps-') and method(n)==('B',0)]
ps=[(k(n),n) for n in fin if n.startswith('ps-') and method(n)[1]==0]
sed.sort(); ps.sort(); print(len(sed),len(ps))
def pick(v,m):
    idx=[int(i*(len(v)-1)/(m-1)) for i in range(m)]; return [v[i] for i in idx]
sel=pick(sed,min(5,len(sed)))+pick(ps,5)
print(sel)
open(R+'/samp/l3.txt','w').write('\n'.join(n for _,n in sel)+'\n')
EOF
rm -rf samp/t3; mkdir -p samp/t3; for n in $(cat samp/l3.txt); do cp -r final/$n samp/t3/; done; ls samp/t3 | wc -l; (nohup bash /app/harness/sample.sh samp/t3 samp/l3.txt 2 samp/s3 20 > logs/s3.log 2>&1 &); sleep 1; cat logs/asm1.log | tail -3; date