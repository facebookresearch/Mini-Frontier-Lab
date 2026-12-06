"""Turn real discrepancies into corrections. Never reuse admission/QA/rollout evidence across a change."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,sys,os,re,time,traceback,shutil,tempfile,hashlib
from pack import R,dg,write,sections
from sample import read
from api import chat
A=R/'history';A.mkdir(exist_ok=True)
def rotate(p,new,h):
 assert dg(p)==h
 archive=A/p.name/h;archive.parent.mkdir(exist_ok=True)
 if archive.exists():return False
 os.rename(p,archive);os.rename(new,p)
 return True
def prose(n,h,issues):
 p=R/'cand'/n;st=read(R/'stats'/(n+'.json'));fam=st['fam']
 if fam=='manual':return # handled in the full ticket lane
 try:
  old=(p/'instruction.md').read_text()
  markers=['Implement **/work/','Write **/work/report.sql','Deliver **/work/','Install the production transformation']
  cut=min([old.index(s) for s in markers if s in old] or [len(old)])
  if cut==len(old):return
  overview=old[:cut].strip();tail=old[cut:]
  if not overview:return
  src='\n'.join(f'{x.name}\n{x.read_text()}' for x in sorted((p/'environment/work').glob('*.py')) if x.name not in ('run-press.py',))
  text,*_=chat([dict(role='system',content="""Edit just the original task overview to remove demonstrated contradictions. Keep the same real objective, valid data domain and schemas, preserving all useful correct promises. Write precise prose grounded in the shown executable specification and any relevant profile. Do not add new requirements or examples; do not mention editing, tests, generator seeds, model, reward or solutions. A fixed interface and acceptance section follows, so don't duplicate it. Return only the finished Markdown overview including a task-specific short title."""),dict(role='user',content='Overview:\n'+overview+'\nFixed text following it:\n'+tail+'\nReviewer findings:\n'+json.dumps(issues)+'\nImplemented/public schema:\n'+src[:75000])],'d',5700,.2,False)
  new=text.strip()
  if new.startswith('```'):new='\n'.join(new.splitlines()[1:-1]).strip()
  assert 90<len(new)<15000 and new!=overview
  with tempfile.TemporaryDirectory(dir=R/'tmp') as t:
   d=Path(t)/'fixed';shutil.copytree(p,d);write(d/'instruction.md',new+'\n\n'+tail)
   if not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,rev='evidence-prose',prior=h);write(R/'stats'/(n+'.json'),json.dumps(st))
  # Input/implementation probes correspond to unchanged bytes. Record their provenance on the new hash.
  v=read(R/'probe'/(n+'.json'))
  if v.get('hash')==h:v.update(hash=nh,carried_from=h);write(R/'probe'/(n+'.json'),json.dumps(v))
  print(time.strftime('%H:%M:%S'),'prose revised',n,flush=True)
 except Exception as e:print('prose repair issue',n,str(e)[:150],flush=True)
def recode(n,h,issue):
 p=R/'cand'/n;st=read(R/'stats'/(n+'.json'));fam=st['fam'];raw=R/'raw'/(n+'.txt')
 if fam not in ('sql','inv','opt','fast','codec','rpc','compile','xslt','ps','jq') or not raw.is_file():return
 try:
  original=raw.read_text();sc=sections(original)
  sysmsg=(R/'prompts'/fam).read_text()
  msg='A real fresh-input verification failed outside the initial frozen checks, or a second reader confirmed a technical problem. Fix its ROOT CAUSE on the documented domain. Never special-case a named seed or an expected value. Emit ONLY changed sections, using exact === NAME === headers. Retain the hard kernel and all logical requirements. If a reference cannot handle valid input, fix the reference (do not hide the case).\nFindings:\n'+json.dumps(issue)+'\nSource draft:\n'+original[:105000]
  text,*_=chat([dict(role='system',content=sysmsg),dict(role='user',content=msg)],'d',15000,.38,True,budget=4200)
  changes=sections(text);assert changes and changes.keys() & {'PROGRAM','CONTRACT','PROFILE'}
  sc.update(changes);keys=['OVERVIEW']+(['SCHEMA'] if fam=='sql' else [])+['CONTRACT']+([] if fam in ('ps','jq') else ['PROGRAM'])+['PROFILE']
  nr='\n'.join('=== '+k+' ===\n'+sc[k] for k in keys)
  for k in ('CONTRACT','PROFILE'):compile(sc[k],k,'exec')
  # Rebuild from the new source outside cand; pack() normally publishes to cand only. Move flawed current version to history.
  assert dg(p)==h
  archive=A/n/h;archive.parent.mkdir(exist_ok=True)
  if archive.exists():return
  os.rename(p,archive);write(archive.parent/(h+'-issue.json'),json.dumps(issue))
  write(archive.parent/(h+'-draft'),original)
  tmp=raw.with_suffix('.recode');tmp.write_text(nr);tmp.replace(raw)
  print(time.strftime('%H:%M:%S'),'code repair submitted',n,list(changes),flush=True)
 except Exception as e:print('code repair issue',n,str(e)[:150],flush=True)
def main():
 seen=set();pending={}
 with ThreadPoolExecutor(19) as ex:
  while not (R/'REVISE_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()}
   for f in (R/'stats').glob('*.json'):
    if len(pending)>=19:break
    st=read(f);n=f.stem;h=st.get('hash');p=R/'cand'/n
    if not h or (n,h) in seen or not p.exists() or len(list((A/n).glob('*-issue.json')))>=3:continue
    v=read(R/'probe'/f.name);cf=read(R/'confirm'/f.name)
    if v.get('hash')==h and v.get('ok')==False:act=recode;issue=v
    elif cf.get('hash')==h and cf.get('ok')==False and cf.get('kind')=='prose' and not st.get('rev'):act=prose;issue=cf['issues']
    elif cf.get('hash')==h and cf.get('ok')==False and cf.get('kind') not in ('prose','none'):act=recode;issue=cf['issues']
    else:continue
    seen.add((n,h));pending[n]=ex.submit(act,n,h,issue)
   time.sleep(3)
if __name__=='__main__':main()
