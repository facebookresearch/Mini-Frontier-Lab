cat >sampler_health.py <<'PY'
"""Distinguish missing result files from genuine live harness processes, without changing any harness artifact."""
from pathlib import Path
import time,json,os,re
from collections import Counter
from pack import R,write
from sample import read
D=R/'runner-health';D.mkdir(exist_ok=True)
def processes():
 a=set();b=set()
 for p in Path('/proc').glob('[0-9]*'):
  try:cmd=(p/'cmdline').read_bytes().decode().split('\0')
  except:continue
  if 'shared_harness.runner' in cmd and '--output' in cmd:
   try:a.add(Path(cmd[cmd.index('--output')+1]).parents[1].name)
   except:pass
  elif cmd and Path(cmd[0]).name=='bash' and any('sample' in Path(x).name and x.endswith('.sh') for x in cmd[1:4]):
   for k in cmd[1:]:
    m=re.match(r'/tmp/lab/studies/(s[0-9]+)/out/?$',k)
    if m:b.add(m[1])
 return a,b
def census():
 live,launch=processes();r=Counter();potential=[];now=time.time()
 for f in (R/'studies').glob('s*/key.json'):
  age=now-f.stat().st_mtime;g=f.parent.name;bad=False
  for n,info in read(f).items():
   for k in info.get('seeds',range(1,info['k']+1)):
    if (f.parent/'out/run'/f'{n}--seed-{k}'/'result.json').exists():continue
    if g in live:r['running']+=1
    elif g in launch or age<180:r['launching']+=1
    else:r['no_controller']+=1;bad=True
  if bad:potential.append(g)
 return r,set(potential)
def main():
 prev=set();times={}
 while not (R/'HEALTH_STOP').exists():
  v,b=census();now=time.time()
  for g in b:
   times.setdefault(g,now)
   if g in prev and now-times[g]>=18 and not (D/(g+'.json')).exists():
    write(D/(g+'.json'),json.dumps(dict(batch=g,first_seen=times[g],last_seen=now,why='no shared harness runner or launch shell on two process censuses, batch older than 3 minutes, at least one absent result')))
  for g in set(times)-b:times.pop(g,None)
  write(D/'current',json.dumps(dict(time=now,**v)));print(time.strftime('%H:%M:%S'),dict(v),flush=True);prev=b;time.sleep(20)
if __name__=='__main__':main()
PY
cat >stable_sample.py <<'PY'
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
PY
python3 - <<'PY'
from pathlib import Path as P
p=P('sample.py');s=p.read_text().replace("else 'O' if cat=='open' else 'U'","else ('U' if (R/'runner-health'/(st.parent.name+'.json')).is_file() else 'O') if cat=='open' else 'U'")
p.write_text(s)
p=P('evidence_ledger.py');s=p.read_text().replace("else 'O' if ca=='open' else 'U'","else ('U' if (R/'runner-health'/(key.parent.name+'.json')).is_file() else 'O') if ca=='open' else 'U'").replace("    sec=j.get('timings',{}).get('agent_seconds');","    if ca=='open' and state=='U':ca='missing_no_live_controller'\n    sec=j.get('timings',{}).get('agent_seconds');")
s=s.replace("Ranked placement headers affect only the upstream DP replica.","Ranked placement headers affect only the upstream DP replica. The later durable cohort uses new unique seed numbers to replace launches without a surviving controller. Those missing-result launches are listed as other, never as finished failures.")
p.write_text(s)
for n in ['PANEL_STOP','RANKSAMPLE_STOP','SCHED_STOP']:P(n).touch()
PY
python3 -m py_compile sampler_health.py stable_sample.py sample.py evidence_ledger.py
python3 -u sampler_health.py >logs/sampler-health 2>&1