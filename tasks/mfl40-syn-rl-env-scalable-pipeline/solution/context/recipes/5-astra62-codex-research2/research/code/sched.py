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
    if F>=3:continue
    if not used:seq=(1,)
    elif F and len(used)<4:seq=(min(k for k in (1,2,3,4) if k not in used),)
    elif len(used)==1 and fam in cfg.get('pair',['manual','sqlvm','rpc','jq','ps','bridge','pipeline','compile']) and not F:seq=(2,)
    else:continue
    if any((n,h,k) in reserved for k in seq):continue
    if reject and not F:continue
    prior=cfg.get('prior',{}).get(fam,5 if fam.startswith('field-') else 0)
    proxy=read(R/'blind'/n/(h+'.json'))
    weight=prior+5*F+2.6*bool(st.get("archive_docs"))+1.9*bool(st.get("extended"))-1.5*S + 1.1*(proxy.get('state')=='fail')-3.2*(proxy.get('state')=='pass') + .45*(q.get('ok')==True) + .22*q.get('hard',3)+rng.random()*1.3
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
