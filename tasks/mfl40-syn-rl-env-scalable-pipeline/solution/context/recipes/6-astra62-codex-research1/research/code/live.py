"""Snapshot, admit, sample and retain machine-readable evidence for exact versions."""
from pathlib import Path
import random,hashlib,subprocess,os,sys,time,json,shutil,traceback,collections,argparse
from api import ROOT as R
D=Path('/app/output/tasks')
def digest(p):
    h=hashlib.sha256()
    for f in sorted(i for i in p.rglob('*') if i.is_file()):
        h.update(str(f.relative_to(p)).encode()+b'\0'+str(f.stat().st_mode&511).encode()+b'\0'+f.read_bytes()+b'\0')
    return h.hexdigest()
def js(p,x):
    t=p.with_suffix('.writing');t.write_text(json.dumps(x,ensure_ascii=False));t.replace(p)
def read(p,default=None):
    try:return json.loads(p.read_text())
    except:return default
def ctl(s,default):
    try:return int((R/'ctl'/s).read_text().strip())
    except:return default
def method(s):return (R/'ideas'/s).read_text().split('|',1)[0]
def batches(tag, limit):
    i=0; jobs={};inflight=set()
    reg=R/('adm' if tag=='adm' else 'seen')
    root=R/('stage' if tag=='adm' else 'rolls');root.mkdir(exist_ok=True)
    pend=R/'checks'; pend.mkdir(exist_ok=True)
    admitted=R/'admitted';admitted.mkdir(exist_ok=True)
    counter=lambda d:([read(f,{}) for f in d.glob('*.json')])
    while True:
        for st,(proc,items,rem,k) in list(jobs.items()):
            for s in list(rem):
                dg=items[s]
                if tag=='adm':
                    rec=read(st/'check_results'/s/'task.json')
                    if not rec:continue
                    ok=(rec.get('admitted') and rec.get('oracle')==[1,1] and rec.get('nop')==[0,0] and rec.get('regrade')==[1] and rec.get('probes',{}).get('touch')==0 and not rec.get('probe_pass'))
                    js(reg/(s+'.json'),dict(slug=s,dg=dg,ok=bool(ok),path=str(st),method=method(s)))
                    if ok and not (admitted/s).exists():
                        shutil.copytree(st/'tasks'/s,admitted/s)
                        if not (R/'ctl'/'managed').exists() and not (D/s).exists() and len(list(D.iterdir()))<400:
                            shutil.copytree(admitted/s,D/s)
                    print('admission',s,bool(ok),str(st),flush=True)
                else:
                    results=[read(p) for p in (st/'out/run').glob(s+'--seed-*/result.json')]
                    if len(results)<k:continue
                    for r in results:
                        js(R/'outcomes'/(st.name+'__'+s+'__'+str(r.get('seed',r.get('attempt_id','u')))+'.json'),{a:r.get(a) for a in ['attempt_id','seed','category','agent_exit','format_error_at_token_cap','n_steps','total_tokens','error']}|dict(slug=s,dg=dg,batch=st.name,method=method(s)))
                    print('sample',s,[r.get('category') for r in results],flush=True)
                rem.remove(s);inflight.discard(s)
            if proc.poll() is not None:
                for s in rem:
                    inflight.discard(s);print('no receipt',st,s,flush=True)
                del jobs[st]
        if (R/'ctl'/('stop-'+tag)).exists():
            if not jobs:break
            time.sleep(2);continue
        max_active=ctl(tag+'-workers',limit)
        batch=max(1,ctl(tag+'-batch',10 if tag=='sample' else 16))
        # Each active identity counts against the budget until its receipt appears.
        busy=sum(len(rem)*k for proc,items,rem,k in jobs.values())
        free=max_active-busy
        if free>0 and len(jobs)<(30 if tag=='sample' else 9):
            src=R/('candidates' if tag=='adm' else 'admitted')
            pool=[]
            for p in src.iterdir():
                s=p.name
                if s in inflight or not (p/'task.toml').is_file():continue
                if tag=='adm' and not (R/'meta'/(s+'.json')).exists():continue
                if (reg/(s+'.json')).exists():continue
                if (R/'hold'/s).exists():continue
                pool.append(s)
            random.Random(781+i).shuffle(pool)
            if tag=='sample':
                # Prefer clean audited tickets once there is a surplus. Pilot spans all families.
                pool.sort(key=lambda s: not (read(R/'qa'/(s+'.json'),{}).get('ok')))
            k=ctl('sample-k',1) if tag=='sample' else 1
            if pool and free>=k and (not jobs or len(pool)>=min(3,free//k) or (i<4)):
                selected=pool[:min(free//k,batch)]
                i+=1
                st=root/(tag+'-'+str(int(time.time()))+'-'+str(i))
                (st/'tasks').mkdir(parents=True)
                dg={}
                for s in selected:
                    shutil.copytree(src/s,st/'tasks'/s)
                    dg[s]=digest(st/'tasks'/s)
                (st/'list').write_text('\n'.join(selected)+'\n');js(st/'digests.json',dg)
                if tag=='adm':
                    cmd=['bash','/app/harness/check_tasks.sh',str(st/'tasks'),str(st/'list'),str(len(selected))]
                else:
                    cmd=['bash','/app/harness/sample.sh',str(st/'tasks'),str(st/'list'),str(k),str(st/'out'),str(len(selected)*k)]
                    for s in selected:js(reg/(s+'.json'),dict(slug=s,dg=dg[s],path=str(st),k=k))
                with (st/'run.log').open('w') as log:proc=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT)
                jobs[st]=(proc,dg,set(selected),k);inflight.update(selected)
                print('launched',tag,st.name,len(dg),flush=True)
                if tag=='sample' and i==1:time.sleep(4)
        time.sleep(2)
if __name__=='__main__':batches(sys.argv[1],int(sys.argv[2]))
