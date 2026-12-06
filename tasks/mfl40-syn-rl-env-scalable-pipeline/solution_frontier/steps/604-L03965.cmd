cat >partial_replay.py <<'PY'
"""For abandoned runs only, inspect a uniquely matched container and independently replay any self-contained answer as a diagnostic."""
from pathlib import Path
from datetime import datetime,timezone
from concurrent.futures import ThreadPoolExecutor
from collections import defaultdict
import json,os,time,tempfile,subprocess,random,hashlib,sys
from pack import R,write
from sample import read
from blind import entry,probe
D=R/'partial-replay';D.mkdir(exist_ok=True)
def containers():
 ids=subprocess.check_output(['docker','ps','-q','--filter','name=synthetic-rollout-'],text=True).split()
 s=defaultdict(list)
 for j in range(0,len(ids),100):
  fmt='{{.Name}} {{.Image}} {{.Created}}'
  r=subprocess.run(['docker','inspect','--format',fmt,*ids[j:j+100]],text=True,capture_output=True)
  for line in r.stdout.splitlines():
   n,im,tm=line.split();ds=datetime.fromisoformat(tm.replace('Z','+00:00')).timestamp();s[im].append((n.lstrip('/'),ds))
 return s
def run(f,n,st,k,p,q,out,cid,how,steps,ent):
 w=out.parent;w.mkdir(parents=True,exist_ok=True);h=st['hash']
 try:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   d=Path(td);answer=d/'answer'
   r=subprocess.run(['docker','cp',cid+':'+ent,str(answer)],text=True,capture_output=True,timeout=22)
   if r.returncode or not answer.is_file() or answer.is_symlink() or not(25<answer.stat().st_size<1800000):
    v=dict(state='no_self_contained_file')
   else:
    ans=answer.read_text();state,why=probe(p,ans,ent);v=dict(state='passes_exact_original_verifier' if state=='pass' else 'not_passing_at_snapshot' if state=='fail' else 'inconclusive',digest=hashlib.sha256(ans.encode()).hexdigest(),diagnostic=why[-800:],size=len(ans))
  v.update(hash=h,task=n,seed=k,batch=f.parent.name,family=st['fam'],matched_container=cid,match=how,completed_agent_commands=steps)
  write(out,json.dumps(v));print(time.strftime('%H:%M:%S'),n,k,v['state'],steps,flush=True)
 except Exception as e:write(out,json.dumps(dict(hash=h,task=n,seed=k,state='unavailable',why=str(e)[-220:])))
def main():
 seen=set();pd={};rng=random.Random(5684)
 with ThreadPoolExecutor(6) as ex:
  while not (R/'PARTIAL_STOP').exists():
   pd={k:v for k,v in pd.items() if not v.done()}
   if len(pd)>=6:time.sleep(4);continue
   cids=containers();jobs=[];claims=defaultdict(list)
   for f in (R/'studies').glob('s*/key.json'):
    for n,j in read(f).items():
     h=j['hash'];fm=read(R/'stats'/(n+'.json')).get('fam','');ent=entry(fm,n) or {'scan':'/work/commission.py','fieldbook':'/work/portable.py','campaign':'/work/plan.py','campaign-long':'/work/plan.py','coupled':'/work/commission.py'}.get(fm)
     if not ent:continue
     p=f.parent/'tasks'/n
     for k in j.get('seeds',range(1,j['k']+1)):
      q=f.parent/'out/run'/f'{n}--seed-{k}';tf=q/'trajectory.json'
      if not tf.is_file() or not (q/'empty-global-config').exists():continue
      v=read(tf);im=v.get('info',{}).get('config',{}).get('environment',{}).get('image_id');tm=(q/'empty-global-config').stat().st_mtime;c=cids.get(im,[])
      choices=sorted((abs(t-tm),cid,t-tm) for cid,t in c)
      # Require one image-matching container close to this invocation's actual environment initialization.
      if not choices or choices[0][0]>22 or len(choices)>1 and choices[1][0]<choices[0][0]+5:continue
      _,cid,delta=choices[0];claims[cid].append((n,h,k)) # Include living attempts to prevent accidental attribution.
      if not (R/'runner-health'/(f.parent.name+'.json')).is_file() or (q/'result.json').exists():continue
      out=D/n/h/(str(k)+'.json');key=n,h,k
      if out.is_file() or key in pd or key in seen:continue
      steps=sum(bool(m.get('tool_calls')) for m in v.get('messages',[]));pri=min(30,steps)/12.+.5*(fm in ('archive','manual','ps','sqlvm'))+rng.random()
      jobs.append((pri,key,(f,n,dict(hash=h,fam=fm),k,p,q,out,cid,dict(image=im,created_delta_seconds=round(delta,3)),steps,ent)))
   for _,key,args in sorted(jobs,reverse=True):
    if len(pd)>=6:break
    if len(claims[args[7]])!=1:continue
    seen.add(key);pd[key]=ex.submit(run,*args)
   time.sleep(8)
if __name__=='__main__':main()
PY
python3 -m py_compile partial_replay.py
python3 -u partial_replay.py >logs/partial-replay 2>&1