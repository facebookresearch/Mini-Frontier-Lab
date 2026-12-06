cat > ranked_relay.py <<'PY'
"""Use the harness relay unchanged; send a hardware placement header to the second identical DP replica."""
from pathlib import Path
import sys
sys.path.insert(0,'/app/harness')
from harness_ext.stream_relay import Server,make_handler
name='qwen38-27b'
Server(('127.0.0.1',18081),make_handler({name:'http://127.0.0.1:8001'},Path('/run/rsi-agent/relay_token').read_text().strip(),{name:'none'},3600,True,{name:{'X-data-parallel-rank':'1'}})).serve_forever()
PY
cat > rank_sample.py <<'PY'
from sched import go as basego
from sample import stats,read
from pack import R,write,dg
from concurrent.futures import ThreadPoolExecutor
import time,json,random,re,subprocess,shutil,urllib.request,collections
def launch(group,k):
 d=R/'studies'/('s'+str(time.time_ns()));(d/'tasks').mkdir(parents=True)
 keys={}
 for _,n,h in group:
  p=R/'cand'/n;dest=d/'tasks'/n
  if not p.is_dir():continue
  shutil.copytree(p,dest)
  if dg(dest)!=h:shutil.rmtree(dest);continue
  keys[n]=dict(hash=h,k=1,seeds=[k],route='replica1')
 if not keys:return
 write(d/'key.json',json.dumps(keys));write(d/'names','\n'.join(keys)+'\n')
 script=R/'studies'/d.name/'sample-replica.sh'
 src=open('/app/harness/sample.sh').read().replace('18080','18081').replace('$(seq 1 "$K")',str(k))
 write(script,src,0o755)
 print(time.strftime('%H:%M:%S'),'replica1',len(keys),'x seed',k,flush=True)
 with (d/'sample.log').open('w') as log:subprocess.run(['bash',str(script),str(d/'tasks'),str(d/'names'),'1',str(d/'out'),str(len(keys))],stdout=log,stderr=log)
def main():
 pend=set();reserved=set();rng=random.Random(1751)
 with ThreadPoolExecutor(24) as ex:
  while not (R/'RANKSAMPLE_STOP').exists():
   pend={v for v in pend if not v.done()};s=stats();live=sum(b=='O' for v in s.values() for _,b in v)
   own=0
   for key in (R/'studies').glob('s*/key.json'):
    for n,info in read(key).items():
     if info.get('route')=='replica1':own+=sum(b=='O' and k in info['seeds'] for k,b in s.get((n,info['hash']),[]))
   try:
    metrics=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode()
    use=float(re.search('^vllm:kv_cache_usage_perc\\{engine="1"[^\n]+? ([0-9.]+)',metrics,re.M)[1])
    wait=float(re.search('^vllm:num_requests_waiting\\{engine="1"[^\n]+? ([0-9.]+)',metrics,re.M)[1])
   except:time.sleep(5);continue
   if live>=244 or own>=72 or use>.84 or wait>6 or len(pend)>=22:time.sleep(5);continue
   by=collections.defaultdict(list)
   for p in (R/'adm').glob('*.json'):
    a=read(p);h=a.get('hash');n=p.stem;st=read(R/'stats'/p.name);f=st.get('fam')
    if not (h and a.get('ok') and h==st.get('hash') and f in ('archive','manual','sqlvm','synth','bridge','ps','jq','releng','sheet','qualify')):continue
    rr=s.get((n,h),[]);used={k for k,b in rr}
    if any(b=='O' for k,b in rr) or len(used)>=4:continue
    F=sum(b=='F' for k,b in rr);S=sum(b=='S' for k,b in rr)
    if len(used)>0 and F==0:continue
    k=next(v for v in (1,2,3,4) if v not in used)
    if (n,h,k) in reserved:continue
    q=read(R/'qa'/p.name);v=read(R/'probe'/p.name)
    if v.get('hash')==h and v.get('ok')==False:continue
    # Purposeful cohort for new mechanisms, plus the documented archive vs prose control.
    pri={'archive':12,'synth':12.4,'bridge':12,'manual':9.5,'sqlvm':9.2,'ps':7,'jq':9,'sheet':12.4,'qualify':8}.get(f,7)
    pri+=1.5*bool(st.get('archive_docs'))+2.2*F+1*(q.get('ok')==True)+rng.random()*3
    if q.get('ok')==False:pri-=3
    by[k].append((pri,n,h))
   if by:
    k=max(by,key=lambda x:max(r[0] for r in by[x]));g=sorted(by[k],reverse=True)[:min(9,72-own,244-live)]
    if g:
     reserved.update((n,h,k) for _,n,h in g);pend.add(ex.submit(launch,g,k))
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile ranked_relay.py rank_sample.py
/opt/harness-venv/bin/python -u ranked_relay.py > logs/replica-relay 2>&1