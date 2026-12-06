from pathlib import Path
import os,time,json,shutil,subprocess,random,hashlib,sys
from concurrent.futures import ThreadPoolExecutor
from pack import dg
R=Path('/tmp/lab')
def run(batch,ds):
 st=R/'checks'/batch;(st/'tasks').mkdir(parents=True)
 for p in list(ds):
  try:shutil.copytree(p,st/'tasks'/p.name)
  except (FileNotFoundError,shutil.Error):
   shutil.rmtree(st/'tasks'/p.name,ignore_errors=True);ds.remove(p)
 if not ds:return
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
     try:v=(p/'instruction.md').stat().st_mtime_ns
     except FileNotFoundError:continue
     if seen.get(p.name)==v:continue
     a=R/'adm'/f'{p.name}.json'
     if a.exists() and json.loads(a.read_text()).get('hash')==dg(p):seen[p.name]=v;continue
     ds.append(p)
    def priority(x):
     try:fam=json.loads((R/'stats'/(x.name+'.json')).read_text()).get('fam','')
     except:fam=''
     return (-int(fam in ('repo','fieldbook','coupled','campaign-long')),x.stat().st_mtime if x.exists() else 0,x.name)
    ds.sort(key=priority)
    ds=ds[:12]
    if ds and (len(ds)>=4 or total<3 or (R/'adm-flush').exists()):
     for p in ds:seen[p.name]=(p/'instruction.md').stat().st_mtime_ns
     total+=1;batch=f'ab{pid}-{total:03d}';futures.add(ex.submit(run,batch,ds))
   time.sleep(1.5)
if __name__=='__main__':main()
