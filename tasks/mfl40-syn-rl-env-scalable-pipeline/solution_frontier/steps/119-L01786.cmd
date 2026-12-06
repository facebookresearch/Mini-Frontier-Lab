python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/sample.py');s=p.read_text().replace("for n in range(1, info['k']+1):","for n in info.get('seeds',range(1,info['k']+1)):");p.write_text(s)
p=Path('/tmp/lab/metrics.py');s=p.read_text().replace("fam in ('bank','mathbank','manual')","fam in ('bank','mathbank','manual','sqlvm','bridge') or fam.startswith('field-')");p.write_text(s)
PY
cat > /tmp/lab/sched.py <<'PY'
"""Stream exact-file cohorts, using official sample.sh for first seeds and its unchanged runner/settings for later seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,json,shutil,random,subprocess,re,collections,math
from sample import stats,read
from pack import R,dg,write
def go(selected,seeds):
 batch='s'+str(time.time_ns());st=R/'studies'/batch;(st/'tasks').mkdir(parents=True)
 key={}
 for q in selected:
  n=q[1];p=R/'cand'/n;d=st/'tasks'/n
  if not p.is_dir():continue
  shutil.copytree(p,d);h=dg(d)
  if h!=q[2]:shutil.rmtree(d);continue
  key[n]=dict(hash=h,k=len(seeds),seeds=seeds)
 if not key:return
 write(st/'key.json',json.dumps(key));lst=st/'names';write(lst,'\n'.join(key)+'\n')
 if seeds==list(range(1,len(seeds)+1)):script='/app/harness/sample.sh'
 else:
  # Only change the seq supplying seed numbers to make_manifest. All model/agent/backend settings stay official.
  f=st/'sample-specific-seeds.sh';write(f,Path('/app/harness/sample.sh').read_text().replace('$(seq 1 "$K")',' '.join(map(str,seeds))),0o755);script=str(f)
 print(time.strftime('%H:%M:%S'),'launch',len(key),'x',seeds,batch,flush=True)
 with (st/'sample.log').open('w') as log:
  subprocess.run(['bash',script,str(st/'tasks'),str(lst),str(len(seeds)),str(st/'out'),str(len(key)*len(seeds))],stdout=log,stderr=log)
def main():
 rng=random.Random(882);pend=set();reserved=set()
 with ThreadPoolExecutor(80) as ex:
  while not (R/'SCHED_STOP').exists():
   pend={f for f in pend if not f.done()};s=stats();live=sum(b=='O' for l in s.values() for _,b in l);cfg=read(R/'scheduler.json')
   cap=cfg.get('cap',185);room=cap-live
   if room<1 or len(pend)>=78:time.sleep(3);continue
   possibilities=collections.defaultdict(list)
   for p in (R/'cand').iterdir():
    n=p.name;st=read(R/'stats'/(n+'.json'));h=st.get('hash');fam=st.get('fam')
    if not h:continue
    ad=read(R/'adm'/(n+'.json'))
    if not ad.get('ok') or ad.get('hash')!=h:continue
    v=read(R/'probe'/(n+'.json'));q=read(R/'qa'/(n+'.json'));cf=read(R/'confirm'/(n+'.json'))
    if v.get('hash')==h and v.get('ok')==False:continue
    if q.get('hash')==h and q.get('ok')==False and cf.get('hash')==h and cf.get('ok')==False:continue
    slots=s.get((n,h),[]);used={k for k,b in slots};S=sum(b=='S' for _,b in slots);F=sum(b=='F' for _,b in slots)
    if any(b=='O' for _,b in slots):continue
    reject=(fam in ('codec','bank','mathbank','inv','opt','fast','sql','xslt') and cfg.get('skip_easy',True))
    if F>=2 and len(used)>=2:continue
    if not used:seq=(1,)
    elif F and len(used)<4:seq=(min(k for k in (1,2,3,4) if k not in used),)
    elif len(used)==1 and fam in cfg.get('pair',['manual','sqlvm','rpc','jq','ps','bridge','pipeline','compile']) and not F:seq=(2,)
    else:continue
    if any((n,h,k) in reserved for k in seq):continue
    if reject and not F:continue
    prior=cfg.get('prior',{}).get(fam,5 if fam.startswith('field-') else 0)
    proxy=read(R/'blind'/n/(h+'.json'))
    weight=prior+3*F-1.5*S + 1.1*(proxy.get('state')=='fail')-3.2*(proxy.get('state')=='pass') + .45*(q.get('ok')==True) + .22*q.get('hard',3)+rng.random()*1.3
    if v.get('wrapper_likely'):weight-=8
    if q.get('ok')==False:weight-=3
    possibilities[seq].append((weight,n,h))
   if not possibilities:time.sleep(4);continue
   seq=max(possibilities,key=lambda k:max(x[0] for x in possibilities[k]));ds=sorted(possibilities[seq],reverse=True)[:min(cfg.get('batch',10),room//len(seq))]
   if ds:
    for _,n,h in ds:
     for k in seq:reserved.add((n,h,k))
    pend.add(ex.submit(go,ds,list(seq)))
   time.sleep(3)
if __name__=='__main__':main()
PY
cat > /tmp/lab/scheduler.json <<'EOF'
{"cap":184,"batch":10,"skip_easy":true,"prior":{"sqlvm":11,"manual":9,"jq":10,"ps":9,"rpc":8,"compile":7,"field-rpc":7,"field-compile":7,"field-opt":6,"field-inv":5,"field-fast":4,"bridge":10,"pipeline":11}}
EOF
touch /tmp/lab/SAMPLE_STOP
cat >> /var/log/rsi/research/NOTES.md <<'EOF'
- 04:04–04:12: Split hypothesis about producer leakage into two controls. In the intake arm, the same original solver, input jobs and public acceptance predicate are retained, but the agent gets a compressed bank of actual jobs instead of the model's planting code. All records are exercised. In the field arm an independent model derives a structural input contract and overview from the actual code; the private producer remains. Admit only when all test fixtures plus 27 extra seeds meet the new predicate. Group variants with their original core in the final selector. The intake set is finite so its "probe" receipt is dataset identity plus official full replay, not unseen-input generalization. The early 04:04 joint pass total was 59 (not 60).
- 04:10–04:18: Added paired blind solver and a separate Qwen adjudicator for disputed DeepSeek audit claims, plus evidence-specific repairs with hash invalidation. In Qwen trajectories, camera-rig-session and the SQL cases explicitly read profiles and ran their own differential stress tests. First wrong submission: gcode-fixture-origin seed 1 failed public accept(), seed 2 solved. No infra/timeouts labeled as difficulty. Program-authoring expansion: original nested Python -> jq and PostScript lowering; actual independent small sample comparison for each compiler. Created a manual-only control using the earlier package with up to four *executed* worked cases instead of a public general oracle. First direct hard-mode drafts frequently fail capture/fixture schema, especially check values incorrectly containing expected literal values.
- 04:20–04:26: Designed a second mechanically lowered target: a standalone SQLite recursive query over per-row documents; JSON locals, native arithmetic and call frames. The reference compiler is delivered as code, not a lookup table. A small report with nested loops, auxiliary calls and signed arithmetic matched Python in a real SQLite run. Require capture to agree on deployment and 7 extra inputs, with a 4 CPU-second preflight limit vs public 60. Reallocated Qwen away from easy public readers and finite intakes toward the new solver/compiler/control arms. Supplementary samples use only new seed numbers, official runner flags unchanged.
EOF
cd /tmp/lab && python3 -u sched.py > logs/sched 2>&1