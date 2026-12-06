cat > /tmp/lab/admit.py <<'PY'
from pathlib import Path
import os,time,json,shutil,subprocess,random,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from pack import dg
R=Path('/tmp/lab')
def run(batch,ds):
 st=R/'checks'/batch;(st/'tasks').mkdir(parents=True)
 for p in ds:shutil.copytree(p,st/'tasks'/p.name)
 lst=st/'names';lst.write_text('\n'.join(x.name for x in ds)+'\n')
 with (st/'log').open('w') as log:
  proc=subprocess.Popen(['bash','/app/harness/check_tasks.sh',str(st/'tasks'),str(lst),str(min(12,len(ds)))],stdout=log,stderr=log)
  tracked=set()
  while True:
   for p in ds:
    if p.name in tracked: continue
    report=st/'check_results'/p.name/'task.json'
    if not report.exists():continue
    try:
     j=json.loads(report.read_text());f=st/'check_results'/'format.jsonl';errs={x['task']:x['errors'] for x in map(json.loads,f.read_text().splitlines())}
     h=dg(st/'tasks'/p.name)
     good=bool(h==j['task_sha256'] and j['admitted'] and j['probes'].get('touch')==0 and not j['probe_pass'] and not errs[p.name] and j['oracle']==[1,1] and j['nop']==[0,0] and j['regrade']==[1])
     rec=dict(hash=h,ok=good,oracle=j['oracle'],nop=j['nop'],regrade=j['regrade'],touch=j['probes'],sec=j['seconds'],errors=j['errors'],batch=batch)
     a=R/'adm'/f'{p.name}.json';tmp=a.with_suffix('.tmp');tmp.write_text(json.dumps(rec));tmp.replace(a)
     tracked.add(p.name)
     print(time.strftime('%H:%M:%S'),'admit',p.name,good,round(j['seconds']),flush=True)
    except Exception as e: print('report error',e,flush=True)
   if proc.poll() is not None and (len(tracked)==len(ds) or (st/'exited').exists()):break
   if proc.poll() is not None:(st/'exited').touch()
   time.sleep(1.5)
 shutil.rmtree(st/'tasks',ignore_errors=True)
def main():
 total=0;seen={};rng=random.Random(99)
 futures=set();pid=os.getpid()
 with ThreadPoolExecutor(4) as ex:
  while not (R/'ADM_STOP').exists():
   futures={f for f in futures if not f.done()}
   maxb=int((R/'adm-batches').read_text()) if (R/'adm-batches').exists() else 3
   if len(futures)<maxb:
    ds=[]
    for p in (R/'cand').iterdir():
     if not (p/'task.toml').exists():continue
     v=(p/'instruction.md').stat().st_mtime_ns
     if seen.get(p.name)==v:continue
     a=R/'adm'/f'{p.name}.json'
     if a.exists() and json.loads(a.read_text()).get('hash')==dg(p):seen[p.name]=v;continue
     ds.append(p)
    ds.sort(key=lambda x:(x.stat().st_mtime,x.name))
    ds=ds[:12]
    if ds and (len(ds)>=4 or total<3 or (R/'adm-flush').exists()):
     for p in ds:seen[p.name]=(p/'instruction.md').stat().st_mtime_ns
     total+=1;batch=f'ab{pid}-{total:03d}';futures.add(ex.submit(run,batch,ds))
   time.sleep(1.5)
if __name__=='__main__':main()
PY
cat > /tmp/lab/sample.py <<'PY'
from pathlib import Path
import sys,subprocess,os,json,random,time,shutil
from concurrent.futures import ThreadPoolExecutor
from pack import dg
R=Path('/tmp/lab')
def read(p,fallback={}):
 try:return json.loads(p.read_text())
 except Exception:return fallback
def stats():
 results={}
 for st in (R/'studies').glob('s*/key.json'):
  key=read(st);run=st.parent/'out/run'
  for slug,info in key.items():
   slots=results.setdefault((slug,info['hash']),[])
   for n in range(1, info['k']+1):
    p=run/f'{slug}--seed-{n}'/'result.json'
    r=read(p)
    cat=r.get('category','open');end=r.get('agent_exit')
    state='S' if cat=='resolved' else 'F' if cat=='unresolved' and (end in ('Submitted','LimitsExceeded') or (end=='RepeatedFormatError' and r.get('format_error_at_token_cap'))) else 'O' if cat=='open' else 'U'
    slots.append((n,state))
 return results
def process(ds,k):
 batch=f's{int(time.time()*1000)}';st=R/'studies'/batch
 (st/'tasks').mkdir(parents=True)
 key={}
 for p in ds:
  dst=st/'tasks'/p.name;shutil.copytree(p,dst);key[p.name]=dict(hash=dg(dst),k=k)
 (st/'key.json').write_text(json.dumps(key))
 file=st/'names';file.write_text('\n'.join(key)+'\n')
 print(time.strftime('%H:%M:%S'),'sample',batch,len(ds),'x',k,flush=True)
 with (st/'sample.log').open('w') as log:
  subprocess.run(['bash','/app/harness/sample.sh',str(st/'tasks'),str(file),str(k),str(st/'out'),str(len(ds)*k)],stdout=log,stderr=log)
def main():
 rng=random.Random(1459);launched=set();futs=set();first=True
 with ThreadPoolExecutor(24) as ex:
  while not (R/'SAMPLE_STOP').exists():
   futs={f for f in futs if not f.done()}
   ctrl=read(R/'sample-control.json',dict(cap=88,batch=8,k=2))
   past=stats();live=sum(state=='O' for rec in past.values() for n,state in rec)
   if live<ctrl['cap'] and len(futs)<22:
    pool=[]
    for p in (R/'cand').iterdir():
     nm=p.name;ad=read(R/'adm'/f'{nm}.json')
     if not ad.get('ok') or (nm,ad['hash']) in past or (nm,ad['hash']) in launched:continue
     q=read(R/'qa'/f'{nm}.json');fam=read(R/'work'/f'{nm}.info').get('fam','?')
     if ctrl.get('qa') and q.get('ok')!=True:continue
     if fam not in ctrl.get('fams',['sql','inv','codec','fast','port','delta','compile','cost']):continue
     if nm in ctrl.get('exclude',[]):continue
     pri=ctrl.get('priority',{}).get(fam,0)
     pool.append((pri+rng.random(),nm,p,ad['hash']))
    pool.sort(reverse=True);k=ctrl['k'];n=min((ctrl['cap']-live)//k,ctrl['batch'])
    pick=pool[:max(0,n)]
    if pick and (len(pick)>=min(3,n) or first):
     for _,nm,p,h in pick:launched.add((nm,h))
     futs.add(ex.submit(process,[x[2] for x in pick],k))
     # Avoid startup races for the shared sample relay.
     if first:time.sleep(7);first=False
   time.sleep(3.5)
if __name__=='__main__':main()
PY
cat > /tmp/lab/select.py.tmp <<'PY'
from pathlib import Path
import json,shutil,time,hashlib,os,sys,collections,random
from pack import dg
from sample import read,stats
R=Path('/tmp/lab');out=Path('/app/output/tasks')
def choose():
 res=stats();rows=[]
 exclude=set((R/'exclude.txt').read_text().split()) if (R/'exclude.txt').exists() else set()
 for f in (R/'adm').glob('*.json'):
  ad=read(f);nm=f.stem;p=R/'cand'/nm
  if not ad.get('ok') or not p.is_dir() or nm in exclude:continue
  h=ad['hash'];q=read(R/'qa'/f.name)
  if q and q.get('hash')!=h:q={}
  if q.get('ok')==False:continue
  st=read(R/'stats'/f.name)
  if st.get('hash')!=h:continue
  hits=res.get((nm,h),[]);S=sum(x[1]=='S' for x in hits);F=sum(x[1]=='F' for x in hits)
  fam=st['fam']
  further=read(R/'rank'/f.name)
  value=10.0*bool(q.get('ok'))+6*F-9*S+q.get('hard',3)*0.8+further.get('bonus',0)+int(h[:4],16)/65536
  rows.append((value,nm,h,p))
 rows.sort(reverse=True);rows=rows[:400];wanted={r[1] for r in rows}
 old={d.name for d in out.iterdir() if d.is_dir()}
 for nm in old-wanted:shutil.rmtree(out/nm)
 added=0
 for _,nm,h,p in rows:
  dest=out/nm
  if dest.is_dir() and dg(dest)==h:continue
  tmp=R/'tmp'/('deliver-'+nm)
  if tmp.exists():shutil.rmtree(tmp)
  shutil.copytree(p,tmp)
  if dg(tmp)!=h:shutil.rmtree(tmp);continue
  if dest.exists():shutil.rmtree(dest)
  os.rename(tmp,dest);added+=1
 if added or old-wanted:print(time.strftime('%H:%M:%S'),'delivered',len(wanted),'added',added,'removed',len(old-wanted),flush=True)
if __name__=='__main__':
 while not (R/'SELECT_STOP').exists():
  choose()
  if 'once' in sys.argv:break
  time.sleep(8)
PY
mv /tmp/lab/select.py.tmp /tmp/lab/curate.py
cd /tmp/lab && python3 -u admit.py > logs/admit 2>&1