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
 cutoff=R/'REPORT-CUTOFF.json'
 if cutoff.is_file() and (R/'FREEZE_COMPLETE').is_file():
  for q in read(cutoff).get('rows',[]):results.setdefault((q['task'],q['sha256']),[]).append((q['seed'],q['state']))
  return results
 for st in (R/'studies').glob('s*/key.json'):
  key=read(st);run=st.parent/'out/run'
  for slug,info in key.items():
   slots=results.setdefault((slug,info['hash']),[])
   for n in info.get('seeds',range(1,info['k']+1)):
    p=run/f'{slug}--seed-{n}'/'result.json'
    r=read(p)
    cat=r.get('category','open');end=r.get('agent_exit')
    state='S' if cat=='resolved' else 'F' if cat=='unresolved' and (end in ('Submitted','LimitsExceeded') or (end=='RepeatedFormatError' and r.get('format_error_at_token_cap'))) else ('U' if (R/'runner-health'/(st.parent.name+'.json')).is_file() else 'O') if cat=='open' else 'U'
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
     if fam not in ctrl.get('fams',['sql','inv','codec','fast','xslt','ps','opt','port','delta','compile','cost']):continue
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
