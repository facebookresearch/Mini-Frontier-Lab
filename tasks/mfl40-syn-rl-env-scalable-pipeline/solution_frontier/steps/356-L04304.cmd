cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
p=Path('ranked_relay.py');s=p.read_text().replace("name='qwen38-27b'","name='qwen38-27b'\nrank=int(sys.argv[1]) if len(sys.argv)>1 else 1\nport=18081 if rank==1 else 18082").replace("('127.0.0.1',18081)","('127.0.0.1',port)").replace("'X-data-parallel-rank':'1'","'X-data-parallel-rank':str(rank)");p.write_text(s)
p=Path('rank_sample.py');s=p.read_text().replace('def launch(group,k):','def launch(group,k,rank=1):').replace("route='replica1'","route='replica'+str(rank)").replace(".replace('18080','18081')",".replace('18080',str(18081 if rank==1 else 18082))").replace("'replica1',len(keys)","'replica'+str(rank),len(keys)");p.write_text(s)
PY
cat > /tmp/lab/microcohort.py <<'PY'
"""Purposeful small four-seed panel with the normal harness on DP replica 0 when spare."""
from rank_sample import launch
from sample import stats,read
from select_rules import qverdict
from pack import R,write
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,collections,re,random,json,urllib.request
def main():
 p=R/'panel.json';panel=read(p);pending=set();reserve=set();rng=random.Random(42037)
 with ThreadPoolExecutor(18) as ex:
  while not (R/'PANEL_STOP').exists():
   pending={z for z in pending if not z.done()};s=stats();live=sum(x=='O' for vs in s.values() for _,x in vs)
   try:
    m=urllib.request.urlopen('http://127.0.0.1:8001/metrics',timeout=5).read().decode();kv=float(re.search('^vllm:kv_cache_usage_perc\\{engine="0"[^\n]+? ([0-9.]+)',m,re.M)[1]);w=float(re.search('^vllm:num_requests_waiting\\{engine="0"[^\n]+? ([0-9.]+)',m,re.M)[1])
   except Exception:time.sleep(4);continue
   if live>=279 or kv>.80 or w>7 or len(pending)>=17:time.sleep(4);continue
   desired={'archive':6,'scan':4,'stress':3,'sqlvm':3,'bridge':3,'manual':3,'campaign':4,'ps':2,'synth':2,'repo':3}
   ct=collections.Counter(x['fam'] for x in panel.values());options=[]
   for af in (R/'adm').glob('*.json'):
    n=af.stem;a=read(af);st=read(R/'stats'/af.name);f=st.get('fam');h=st.get('hash')
    if f not in desired or h!=a.get('hash') or not a.get('ok'):continue
    if f=='archive' and not st.get('archive_docs'):continue
    if f=='archive' and not st.get('extended') and int(h[:2],16)%3:continue
    if f=='sqlvm' and read(R/'work'/(st.get('core','')+'.info')).get('fam')!='releng':continue
    if f=='manual' and qverdict(n,h)[0] is not True:continue
    if qverdict(n,h)[0] is False:continue
    idx=n+'|'+h
    if idx not in panel and ct[f]>=desired[f]:continue
    if idx not in panel and any(z.get('n')==n for z in panel.values()):continue
    v=read(R/'probe'/af.name)
    if v.get('hash')==h and v.get('ok')==False:continue
    rr=s.get((n,h),[]);used={k for k,v in rr};S=sum(v=='S' for k,v in rr);F=sum(v=='F' for k,v in rr)
    if len(used)>=4:continue
    if idx not in panel and (S or F):continue
    opts=([k for k in [2,3,4,1] if k not in used and (idx,k) not in reserve])
    if not opts:continue
    cov=read(R/'rank'/af.name);score=2*(idx in panel)+rng.random()+(.8 if f in ['scan','stress','campaign','archive','repo','sqlvm'] else 0)+min(.8,cov.get('new_decision_edges_after_four',0)/30)+.1*(qverdict(n,h)[0] is True)
    options.append((score,n,h,f,opts[0]))
   if options:
    k=max(options)[-1];group=[]
    for _,n,h,f,seed in sorted(options,reverse=True):
     idx=n+'|'+h
     if seed!=k or idx not in panel and ct[f]>=desired[f]:continue
     if idx not in panel:panel[idx]=dict(n=n,hash=h,fam=f);ct[f]+=1
     group.append((0,n,h));reserve.add((idx,k))
     if len(group)>=min(6,279-live):break
    if group:
     write(p,json.dumps(panel));pending.add(ex.submit(launch,group,k,0))
   time.sleep(4)
if __name__=='__main__':main()
PY
/opt/harness-venv/bin/python ranked_relay.py 0 > logs/replica0-relay 2>&1