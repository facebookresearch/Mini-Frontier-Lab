cat > coupled_trials.py <<'PY'
"""Small supplemental exact-hash cohort. The durable panel separately covers repo/fieldbook; no shared task family."""
from pathlib import Path
from rank_sample import launch
from sampler_health import census
from pack import R,dg,write
from sample import stats,read
from select_rules import geth,qverdict
import time,urllib.request,json,random
if __name__=='__main__':
 group=[];t0=time.monotonic();rng=random.Random(523453)
 while time.monotonic()-t0<600 and not (R/'SUPPLEMENT_STOP').exists():
  v,_=census();live=v['launching']+v['running'];s=stats()
  try:
   m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=4).read().decode();val=lambda k,r:float(next(l for l in m.splitlines() if l.startswith('vllm:'+k+'{engine="'+str(r)+'"')).rsplit(' ',1)[1]);rank=min((0,1),key=lambda r:val('kv_cache_usage_perc',r)+.025*val('num_requests_waiting',r))
  except Exception:time.sleep(6);continue
  if live>181 or val('kv_cache_usage_perc',rank)>.88 or val('num_requests_waiting',rank)>4:time.sleep(6);continue
  for p in Path('/app/output/tasks').glob('*'):
   n=p.name;t=read(R/'stats'/(n+'.json'));h=t.get('hash')
   if t.get('fam')!='coupled' or not geth('adm',n,h).get('ok') or qverdict(n,h)[0] is False or s.get((n,h)) or not geth('scope',n,h).get('ok'):continue
   group.append((rng.random(),n,h))
  if len(group)>=3:
   group=sorted(group,reverse=True)[:5];print(time.strftime('%H:%M:%S'),'supplement: exact coupled editions',group,'rank',rank,flush=True);launch(group,1,rank);break
  group=[];time.sleep(8)
PY
python3 -u coupled_trials.py > logs/coupled-trials 2>&1