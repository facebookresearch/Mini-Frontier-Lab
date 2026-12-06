"""Crosswalk without assuming an official wrong answer reflects genuine task difficulty."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,sys,time,random,re,gzip,traceback
from pack import R,dg,write
from sample import read,stats
from audit import material,getjson
from release_review import material as portmat
from manual_review import proc
from api import chat
from learner_diff import artifact
from blind import entry
D=R/'failure-study';D.mkdir(exist_ok=True)
def check(key,n,k,h,state,fam):
 snap=key.parent/'tasks'/n;attempt=key.parent/'out/run'/f'{n}--seed-{k}';w=D/n/h;w.mkdir(parents=True,exist_ok=True);file=w/(str(k)+'.json')
 try:
  exact=(snap/'instruction.md').read_text();grade=(attempt/'verifier/test-output.txt').read_text(errors='replace')[-1600:];ref=(snap/'solution/solve.sh').read_text()
  ent=entry(fam,n);traj=read(attempt/'trajectory.json');progs=artifact(traj,ent) if ent else []
  case=''
  if fam=='manual':
   # Recreate old hash's case cards in its own isolated substrate; do not replace the active package's case cache.
   import subprocess
   r=subprocess.run(['docker','run','--rm','--network','none','--read-only','--cpus','1','--memory','1g','--tmpfs','/tmp:rw,size=100m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(snap/'tests')+':/tests:ro','-v',str(R/'carddump.py')+':/show.py:ro','python:3.12-slim-bookworm','python3','-B','/show.py'],capture_output=True,timeout=40)
   if r.returncode==0:
    x=json.loads(r.stdout);name=re.search(r"Fixture '([^']+)'",grade);matched=[c for c in x if name and c['name']==name[1]]
    case='Exact corresponding fixture(s):\n'+json.dumps(matched or x[:7])[:14500]
  files=portmat(snap) if fam in ('archive','repo') else 'Public ticket:\n'+exact+'\n'+case+'\nSource, files and comparator:\n'+material(snap)[:115000]
  if len(files)>138000:files=files[:138000]+'\n[previews truncated]'
  s,reason,*_=chat([dict(role='system',content="""Audit this actual completed offline engineering rollout. A wrong answer can be caused either by a real implementation mistake or by an underspecified/incorrect task. A solved task can still be underspecified. Assess quality independently of the outcome. Use direct source, the corresponding actual data, and the *specific* failing verifier condition (if any). For a normative public acceptance relation, check if the human-facing statements conflict with it or leave out an extra fact essential to feasibility. For a manual, independently trace the actual case from its published law rather than presuming gold is correct. For exact-source ports verify the public guide and CLI. Distinguish causal from unrelated faults. The optional learner code is a direct transcript extraction, not necessarily the final filesystem; do not assume it is complete or that a later edit is absent. No speculation about unobserved runs. JSON only: {"spec":"clean|defect|uncertain","cause":"learner|spec|oracle|unrelated|uncertain|solved","fact":"short concrete derivation from a boundary, branch or case","where":"exact location","change":"if real, what physically correct change would address this","confidence":"high|medium|low"}. A cause of spec/oracle requires actual evidence of a mismatch in the task, not just that the agent struggled."""),
   dict(role='user',content='Outcome: '+('official resolved, reward 1 (solved)' if state=='S' else 'official finished failure, reward 0')+'\nActual verifier log:\n'+grade+'\n'+case+'\n'+files+'\nMost recent extractable learner file (possibly earlier than final; optional context)\n'+(progs[0][:16500] if progs else 'not available'))],'d',2250,.1,False,json_mode=True)
  v=json.loads(s);assert v['spec'] in ('clean','defect','uncertain');v.update(hash=h,k=k,family=fam,state=state,raw_cause=v.get('cause'));v['cause']='solved' if state=='S' else v['cause']
  write(file,json.dumps(v));print(time.strftime('%H:%M:%S'),n,k,state,v['spec'],v['cause'],flush=True)
 except Exception as e:print('failure-review issue',n,str(e)[:150],flush=True)
def main():
 seen=set();pend={};rng=random.Random(8821)
 with ThreadPoolExecutor(20) as ex:
  while not (R/'FAILSTUDY_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};opts=[]
   for key in (R/'studies').glob('s*/key.json'):
    for n,info in read(key).items():
     h=info['hash'];fam=read(R/'stats'/(n+'.json')).get('fam','?')
     for k in info.get('seeds',range(1,info['k']+1)):
      idi=n,h,k
      if idi in seen or (D/n/h/(str(k)+'.json')).is_file():continue
      j=read(key.parent/'out/run'/f'{n}--seed-{k}'/'result.json')
      if not j:continue
      state='S' if j.get('category')=='resolved' else 'F' if j.get('category')=='unresolved' and (j.get('agent_exit') in ('Submitted','LimitsExceeded') or j.get('agent_exit')=='RepeatedFormatError' and j.get('format_error_at_token_cap')) else ''
      if not state:continue
      if state=='S' and (k!=1 or int(h[:4],16)%7!=0):continue
      opts.append((10*(state=='F')+rng.random(),idi,key,state,fam))
   for _,idi,key,state,fam in sorted(opts,reverse=True)[:max(0,20-len(pend))]:
    seen.add(idi);n,h,k=idi;pend[idi]=ex.submit(check,key,n,k,h,state,fam)
   time.sleep(6)
if __name__=='__main__':main()
