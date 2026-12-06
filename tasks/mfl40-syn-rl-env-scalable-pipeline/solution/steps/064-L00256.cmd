cd /work/forge && python3 - <<'EOF'
import json,random,os
random.seed(5)
rows=[json.loads(l) for l in open('adm/ledger.jsonl')]
names=sorted({r['name'] for r in rows if r['admitted']})
meta={n:json.load(open(f'meta/{n}.json')) for n in names if os.path.exists(f'meta/{n}.json')}
srt=sorted(meta,key=lambda n:meta[n]['ir'])
print('ir quantiles',[meta[srt[int(len(srt)*q)]]['ir'] for q in (0,.25,.5,.75,.99)])
pick=[srt[int(len(srt)*q)] for q in (0.05,0.2,0.35,0.5,0.6,0.7,0.8,0.88,0.94,0.99)]
pick=[p for p in pick if p!='snmp-community-deferred']
open('samp/l1.txt','w').write('\n'.join(pick)+'\n'); print(pick,[meta[p]['ir'] for p in pick])
EOF
mkdir -p samp/t1 && for n in $(cat samp/l1.txt); do cp -r cand/$n samp/t1/; done; (nohup bash /app/harness/sample.sh samp/t1 samp/l1.txt 2 samp/s1 24 > logs/s1.log 2>&1 &); sleep 2; python3 trajstat.py samp/s0/run