"""Source/prose cross-check on Qwen using spare replica capacity; no information from any rollout enters its review."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,os,sys,time,random,urllib.request
from pack import R,write,dg
from sample import read
from select_rules import qverdict
from audit import material as ordinary
from release_review import material as archive
D=R/'crossqa';D.mkdir(exist_ok=True)
def inspect(n,h,f):
 p=R/'cand'/n
 try:
  files=archive(p) if f in ('repo','archive','fieldbook') else ordinary(p)
  if len(files)>126000:files=files[:103000]+'\n[intervening file preview omitted; do not infer omissions in actual release]\n'+files[-18000:]
  proof={k:read(R/k/(n+'.json')) for k in ('stats','probe','adm')}
  dem=read(R/'demorun'/(n+'.json'))
  if dem.get('hash')==h:proof['actual_example_replay']={k:dem.get(k) for k in ['ok','commands','observables']}
  prompt=(R/'prompts/crossqa').read_text()
  data=dict(model='qwen38-27b',messages=[dict(role='system',content=prompt),dict(role='user',content='Original engineering assignment. Measured local runs; no student results:\n'+json.dumps(proof)+'\nPacket files:\n'+files)],temperature=.12,top_p=.95,max_tokens=1700,chat_template_kwargs={'enable_thinking':False},response_format={'type':'json_object'})
  req=urllib.request.Request('http://127.0.0.1:8001/v1/chat/completions',data=json.dumps(data).encode(),headers={'Content-Type':'application/json','X-data-parallel-rank':'0'})
  with urllib.request.urlopen(req,timeout=1200) as r:js=json.load(r)
  j=json.loads(js['choices'][0]['message']['content']);assert type(j.get('ok'))==bool and isinstance(j.get('issues'),list) and len(j['crosswalk'])>=2
  j['ok']=j['ok'] and not j['issues'];j['hard']=min(5,max(1,int(j.get('hard',3))));j.update(hash=h,reader='Qwen source/worker crosswalk, no trajectory input',tokens=js['usage']['completion_tokens'])
  if dg(p)!=h:return
  write(D/(n+'.json'),json.dumps(j));print(time.strftime('%H:%M:%S'),'crosswalk',n,j['ok'],str(j['issues'])[:125],flush=True)
 except Exception as e:print('review unavailable',n,str(e)[:130],flush=True)
def main():
 seen={};pd={};rng=random.Random(2514)
 with ThreadPoolExecutor(30) as ex:
  while not (R/'CROSSQA_STOP').exists():
   pd={n:r for n,r in pd.items() if not r.done()}
   try:
    m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
    kv=float(next(l for l in m.splitlines() if l.startswith('vllm:kv_cache_usage_perc{engine="0"')).rsplit(' ',1)[1])
    w=float(next(l for l in m.splitlines() if l.startswith('vllm:num_requests_waiting{engine="0"')).rsplit(' ',1)[1])
   except Exception:time.sleep(5);continue
   # Leave the full-size rollouts headroom, never queue new reviews behind an occupied replica.
   if kv>=.79 or w>4 or len(pd)>=30:time.sleep(4);continue
   out=Path('/app/output/tasks');opts=[]
   for sf in (R/'stats').glob('*.json'):
    n=sf.stem;st=read(sf);h=st.get('hash');f=st.get('fam');isout=(out/n).is_dir()
    if not h or n in pd or seen.get((n,h),0)>1 or not (R/'cand'/n).is_dir() or (not isout and f not in ('repo','campaign-long','archive','fieldbook','stress')) or f=='manual':continue
    ad=read(R/'adm'/sf.name);v=read(D/sf.name)
    if v.get('hash')==h or ad.get('hash')!=h or not ad.get('ok'):continue
    valid,_,_=qverdict(n,h)
    if valid is False:continue
    # Use a separate reader even for some already-reviewed high-impact editions.
    pri=8*isout+4*(valid is None)+1.8*(f in ('repo','campaign-long','stress'))+1.2*bool(st.get('extended'))+.7*bool(st.get('c_source_solver'))+rng.random()*1.4
    opts.append((pri,n,h,f))
   take=min(6,30-len(pd))
   for _,n,h,f in sorted(opts,reverse=True)[:take]:seen[n,h]=seen.get((n,h),0)+1;pd[n]=ex.submit(inspect,n,h,f)
   time.sleep(4)
if __name__=='__main__':main()
