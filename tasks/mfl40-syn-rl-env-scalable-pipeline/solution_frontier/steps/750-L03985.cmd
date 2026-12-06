cat > lateqa.py <<'PY'
"""Review actual repaired editions, comparing worker prose to the frozen input/legacy/regeneration evidence. Never reuse an older decision."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from api import chat
from audit import material as generic
from release_review import material as archive
from select_rules import geth,qverdict
import time,json,random
D=R/'lateqa';D.mkdir(exist_ok=True)
def inspect(n,st):
 p=R/'cand'/n;h=st['hash'];f=st['fam']
 try:
  mat=(archive if f in ('repo','archive','fieldbook') else generic)(p);projects=[('current admission',geth('adm',n,h)),('independent execution',geth('probe',n,h)),('public example replay',geth('demorun',n,h)),('previous-version public behavior',read(R/'old-compat'/n/(h+'.json'))),('metadata',st)];src='\n'.join(k+' '+json.dumps(v,ensure_ascii=False)[:5600] for k,v in projects if v)+'\nTask files:\n'+mat[:100000]
  ask='You are a new independent quality reader. Assess the complete engineering requirements against the current worker-facing task, source, scenarios and comparator. Are all tested units, operands, formats, order, numeric domain, error behavior, constraints and tie choices specified or standard? Where a file/profile or runnable reference is public and declared normative, verify it is the actual one. Separate earlier-edition errors from these exact files. Do not turn partial output previews into differences, and do not infer that successful mechanical admission proves the specification. Read each format and conditional from actual code, including in generated optional workflows. If you identify a fault, name a specific actual private requirement that conflicts with or is missing from the exact worker text. Return JSON {"ok":true/false,"hard":1 to 5,"crosswalk":["two or more independent comparisons of file/prose clauses with actual code or records"],"issues":[{"where":"actual code","requirement":"contradiction or missing choice"}]}. Only accept if there are zero issues.'
  a,*_=chat([dict(role='system',content=ask),dict(role='user',content=src)],'d',2200,.12,False,json_mode=True);j=json.loads(a);assert type(j['ok']) is bool and isinstance(j['issues'],list) and len(j['crosswalk'])>=2;j.update(ok=j['ok'] and not j['issues'],hash=h,reader='independent post-repair crosswalk with versioned evidence');
  if dg(p)==h:write(D/(n+'.json'),json.dumps(j));print(time.strftime('%H:%M:%S'),n,j['ok'],flush=True)
 except Exception as e:print('late review unavailable',n,str(e)[:160],flush=True)
def main():
 pd={};seen=set();rng=random.Random(991)
 with ThreadPoolExecutor(10) as ex:
  while not (R/'LATEQA_STOP').exists():
   pd={k:v for k,v in pd.items() if not v.done()};opts=[]
   for sf in (R/'stats').glob('*.json'):
    n=sf.stem;st=read(sf);h=st.get('hash');f=st.get('fam');q=2*bool(st.get('audit_diagnostics_clarified'))+3*bool(st.get('dispatch_fix'))+4*bool(st.get('batch_separation'))+2*bool(st.get('profile_repair'))+bool(st.get('confirmed_handoffs'))+bool(st.get('diagnostic_crosswalk'))
    if not q or not h or n in pd or (n,h) in seen or geth('lateqa',n,h) or not geth('adm',n,h).get('ok'):continue
    opts.append((q+1.6*(qverdict(n,h)[0] is None)+rng.random(),n,st))
   for _,n,st in sorted(opts,reverse=True)[:max(0,10-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(inspect,n,st)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -u lateqa.py > logs/lateqa 2>&1