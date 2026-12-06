"""Manage controlled, durable cohorts by actual live process/KV capacity; missing trials are never difficulty observations."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter,defaultdict
import json,time,random,re,sys,os,hashlib,urllib.request
from pack import R,write
from sample import stats,read
from rank_sample import launch
from select_rules import qverdict,geth,branchscore
from sampler_health import census
P=R/'durable-panel.json'
TARGET={'archive':18,'fieldbook':5,'repo':7,'manual':9,'ps':5,'sqlvm':7,'scan':5,'campaign-long':4,'synth':3,'bridge':4,'stress':4,'corrected':2,'jq':2}
def main():
 rng=random.Random(22892);studies=read(P);resv=set();workers=set()
 with ThreadPoolExecutor(36) as ex:
  while not (R/'DURABLE_STOP').exists():
   workers={f for f in workers if not f.done()};s=stats();v,_=census();live=v['launching']+v['running']
   if live>=176 or len(workers)>=34 or int(Path('/sys/fs/cgroup/memory.current').read_text())>355*1024**3:time.sleep(5);continue
   try:
    m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
    def me(k,r):return float(next(l for l in m.splitlines() if l.startswith('vllm:'+k+'{engine="'+str(r)+'"')).rsplit(' ',1)[1])
    rank=min((0,1),key=lambda r:me('kv_cache_usage_perc',r)+.033*me('num_requests_waiting',r));kv=me('kv_cache_usage_perc',rank);wait=me('num_requests_waiting',rank)
   except Exception:time.sleep(5);continue
   if kv>.81 or wait>7:time.sleep(4);continue
   out=Path('/app/output/tasks');counts=Counter(x['group'] for x in studies.values());choices=[];existing=defaultdict(int)
   for af in (R/'adm').glob('*.json'):
    n=af.stem;st=read(R/'stats'/af.name);h=st.get('hash');f=st.get('fam');group='corrected' if st.get('oracle_repairs') or st.get('start_clarified') else f
    if group not in TARGET or not h or not geth('adm',n,h).get('ok') or geth('probe',n,h).get('ok') is False or geth('aged',n,h).get('ok') is False:continue
    if not (out/n).is_dir() and group not in ('repo','fieldbook','corrected','campaign-long','stress'):continue
    val=qverdict(n,h)[0]
    if val is False or group=='manual' and val is not True:continue
    if f=='archive' and not st.get('archive_docs'):continue
    idx=n+'|'+h;rr=s.get((n,h),[]);used={k for k,_ in rr};F=sum(t=='F' for _,t in rr);S=sum(t=='S' for _,t in rr);ongoing=sum(t=='O' for _,t in rr)
    if F+S+ongoing>=4 or S>=2 or F>=2 and ongoing:continue
    if any(vv['n']==n and kk!=idx for kk,vv in studies.items()) and not F and group!='corrected':continue
    if idx not in studies and counts[group]>=TARGET[group] and not F:continue
    k=next((v for v in range(1,13) if v not in used and (idx,v) not in resv),None)
    if k is None:continue
    # Stratify first across arms; finish dense series for selected versions, replace neutral interrupted seeds uniquely.
    coverage=(TARGET[group]-counts[group])/TARGET[group]
    new_score=4.6*coverage if idx not in studies else 1.5
    sample_value=5.6*F-1.8*S-1.3*ongoing+new_score+1.4*(out/n).is_dir()+.7*(val is True)+1.9*(group in ('fieldbook','repo','corrected'))+1.1*(group in ('manual','archive','campaign-long'))+.9*bool(st.get('extended'))+rng.random()*1.6
    choices.append((sample_value,n,h,group,k))
   if choices:
    choices.sort(reverse=True);seed=choices[0][-1];batch=[]
    for _,n,h,g,k in choices:
     if k!=seed:continue
     idx=n+'|'+h
     if idx not in studies and counts[g]>=TARGET[g]:continue
     if idx not in studies:studies[idx]=dict(n=n,hash=h,group=g);counts[g]+=1
     batch.append((0,n,h));resv.add((idx,k))
     if len(batch)>=min(6,176-live):break
    if batch:
     write(P,json.dumps(studies));print(time.strftime('%H:%M:%S'),'actual live',live,'new',len(batch),'seed',seed,'replica',rank,'kv',round(kv,3),flush=True);workers.add(ex.submit(launch,batch,seed,rank))
   time.sleep(4)
if __name__=='__main__':main()
