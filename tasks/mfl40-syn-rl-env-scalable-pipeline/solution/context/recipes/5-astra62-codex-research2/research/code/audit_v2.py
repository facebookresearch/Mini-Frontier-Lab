"""Targeted source-contract reviews on final hashes, preserving admission and execution evidence."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,os,random,traceback
from pack import R,dg,write
from sample import read,stats
from audit import material,getjson
from api import chat
D=R/'audit2';D.mkdir(exist_ok=True)
def check(n,h):
 p=R/'cand'/n;family=read(R/'stats'/(n+'.json')).get('fam');t=time.time()
 try:
  s=__import__('release_review').material(p) if family in ('archive','fieldbook','repo') else material(p)
  if len(s)>152000:s=s[:152000]+f'\nMaterial bounded at 152,000 chars; do not infer missing files or absent content from truncation.'
  evidence={k:read(R/k/(n+'.json')) for k in ('adm','stats','probe')}
  msg="""Check the specification of this original offline engineering task, using only demonstrated obligations. Produce a small crosswalk from what the actual verifier and reference demand to what the worker can see. An explicitly named executable/public source, predicate or complete format writer can fix detailed choices. Case files and the submitted solution are private. A real running witness passing on its own inputs does not prove the accompanying English is accurate: check every material descriptive claim/field against the code. Equally, do not assume the grader compares an unmentioned key or fixed witness without finding that requirement. Cite a trace through a real nontrivial case including units/boundary/order/tie/representation when relevant. The evidence field describes actual offline runs. Binary and gzip previews are prefixes, not incomplete files; admission alone doesn't prove a broad input promise or statement. For a lost-source portability job the original executable is callable and the exact complete release C (if present) and worked examples are worker-visible, so unlisted algorithm internals are not hidden requirements. Verify any field guide against the reference. A resource limit is an obligation; do not reject solely because a slower implementation could time out. Only reject if something concrete is missing/contradicted or the environment/solution demonstrably does not meet its own requirements on supported inputs. Do not judge hardness by underspecification. Return only JSON {"ok":true|false,"issues":[{"kind":"prose|reference|profile|verifier","requirement":"exact obligation requiring a correction","where":"concrete evidence in file/function/actual example","correction":"precise fix"}],"hard":1..5,"crosswalk":["input scope and worker-visible rule","what fixes an edge choice","observable comparator and scope"],"mechanism":"task-specific implementation bottleneck"}. If all is specified, issues must be []."""
  if family in ('archive','fieldbook','repo') and not evidence['stats'].get('archive_docs'):
   msg+=' This interim port may have the archived binary and examples only: evaluate that actual version, not a future guide.'
  result,*_=chat([dict(role='system',content=msg),dict(role='user',content='Measured execution evidence:\n'+json.dumps(evidence)+'\nFiles:\n'+s)],'d',3900,.12,False,json_mode=True)
  j=getjson(result);assert type(j.get('ok'))==bool and isinstance(j.get('issues'),list) and type(j.get('hard'))==int
  j['ok']=j['ok'] and not j['issues'];j.update(hash=h,seconds=int(time.time()-t))
  if dg(p)!=h:return
  write(D/(n+'.json'),json.dumps(j));print(time.strftime('%H:%M:%S'),n,j['ok'],flush=True)
 except Exception as e:print('2nd audit error',n,str(e)[:150],flush=True)
def main():
 pend={};seen={};rng=random.Random(118)
 with ThreadPoolExecutor(75) as ex:
  while not (R/'AUDIT2_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};ss=stats();opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash');fam=st.get('fam')
    if not h or n in pend or seen.get((n,h),0)>=2 or read(D/f.name).get('hash')==h or not (R/'cand'/n).is_dir():continue
    if fam=='manual':continue
    v=read(R/'probe'/f.name);ad=read(R/'adm'/f.name);q=read(R/'qa'/f.name);cf=read(R/'confirm'/f.name)
    if v.get('hash')==h and v.get('ok')==False or ad.get('hash')==h and ad.get('ok')==False:continue
    if fam=='archive' and not st.get('archive_docs') and int(h[:2],16)>15:continue
    out=(Path('/app/output/tasks')/n).is_dir();F=sum(b=='F' for k,b in ss.get((n,h),[]));prior={'fieldbook':9,'repo':12,'campaign-long':11,'archive':8,'synth':7,'sqlvm':7,'ps':6,'bridge':8,'jq':5,'scan':10,'campaign':11,'stress':10}.get(fam,0)
    w=prior+2.8*out+2*F+1.6*(not q or q.get('ok')==False)+.5*bool(ad.get('ok'))+rng.random()*2
    opts.append((w,n,h))
   opts.sort(reverse=True)
   for _,n,h in opts[:max(0,75-len(pend))]:seen[n,h]=seen.get((n,h),0)+1;pend[n]=ex.submit(check,n,h)
   time.sleep(4)
if __name__=='__main__':main()
