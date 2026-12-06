from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib,json,time,traceback
from api import ROOT,chat
from dedup_final import fmt
from selection import read
from duplicates import key
D=ROOT/'semantic-neighbors';D.mkdir(exist_ok=True)
M=ROOT/'manual-pairs';M.mkdir(exist_ok=True)
rows=read(ROOT/'selection/published.json',[]);rows.sort(key=lambda r:r['name'])
def details(r):
 n=r['name'];k=r['key']
 qa=read(ROOT/'qa'/n/(k+'.json'),{});co=read(ROOT/'contracts'/n/k/'report.json',{})
 return (qa.get('challenge','')+' '+co.get('observable','')).strip() or (ROOT/'ideas'/n).read_text()
catalog='\n'.join(f'{i} {r["name"]} -- {details(r)[:260]}' for i,r in enumerate(rows))
syst="""You are screening an original training collection for interchangeable task cores after removal of names, interface and narrative. Given a catalog of compressed statements and then a small target group, identify prospective pairs for dedicated comparison. A near-duplicate asks substantially the same underlying computational or repair problem, only presented differently. A shared runtime, file format, subject, parser architecture or algorithmic primitive is insufficient. Be sensitive to cross-domain duplication that would be missed by a word-overlap search. Suggest up to 8 candidate index pairs, with at least one entry from the target. Return JSON {"pairs":[[i,j],...]}; no proposal is fine if all are distinct. Never recommend a pair solely because both are optimization, table migration, arithmetic, decoding or graph traversal."""
def group(ids):
 d=D/('group-'+str(ids[0])+'.json')
 try:
  msg=catalog+'\n\nCompare these targets against everyone:\n'+'\n'.join(f'{i} {rows[i]["name"]}: '+details(rows[i]) for i in ids)
  answer,_,u=chat([dict(role='system',content=syst),dict(role='user',content=msg)],'q',950,.2,False,json_mode=True)
  a=json.loads(answer);pairs=[]
  for p in a.get('pairs',[]):
   if len(p)==2 and all(type(i) is int and 0<=i<len(rows) for i in p) and p[0]!=p[1] and set(p)&set(ids):pairs.append(tuple(sorted(p)))
  d.write_text(json.dumps(pairs));return pairs
 except Exception:d.with_suffix('.error').write_text(traceback.format_exc()[-750:]);return []
def judge(pair):
 a,b=map(rows.__getitem__,pair);name1,name2=a['name'],b['name'];kk=key(name1,name2)
 if (M/(kk+'.json')).exists():return
 j=read(ROOT/'full-pairs'/(kk+'.json'),{})
 if j.get('same_core') is not None and a['latest'] and b['latest']:return
 ma=Path(a['path']).joinpath('instruction.md').read_text();mb=Path(b['path']).joinpath('instruction.md').read_text()
 prompt="""Compare the two actual terminal engineering assignments. Decide whether their core task is a near-duplicate, including a shared underlying problem with different facade, interface, file encoding or names. Use the real requested functionality and expected reasoning. Overlap at the level of common libraries, domain or normal engineering techniques is insufficient. State the central operation of each and why success would or would not transfer with only superficial translation. Output JSON as requested."""
 try:
  ans,stop,u=chat([dict(role='system',content=prompt),dict(role='user',content=name1+'\n'+ma[:20000]+'\n\n'+name2+'\n'+mb[:20000])],'d',5200,.2,True,budget=1400,json_mode=fmt)
  v=json.loads(ans);v.update(a=name1,b=name2,version_a=a['key'],version_b=b['key']);(M/(kk+'.json')).write_text(json.dumps(v,indent=1))
  if v.get('same_core'):print('shared core',name1,name2,flush=True)
 except Exception:(D/(kk+'.error')).write_text(traceback.format_exc()[-650:])
with ThreadPoolExecutor(max_workers=22) as ex:
 pairs=set(p for ps in ex.map(group,[list(range(i,min(i+18,len(rows)))) for i in range(0,len(rows),18)]) for p in ps)
 print('additional possible pairs',len(pairs),flush=True)
 list(ex.map(judge,sorted(pairs)))
