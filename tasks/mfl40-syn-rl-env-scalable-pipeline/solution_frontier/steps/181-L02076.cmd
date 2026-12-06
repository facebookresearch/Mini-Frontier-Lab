cat > carddump.py <<'PY'
"""Run inside the pristine substrate with the actual verifier's fixture enumerator."""
from pathlib import Path
import sys,json,gzip,random,base64,hashlib
sys.path.insert(0,'/tests')
import cases
def simplify(obj,cap):
 if isinstance(obj,(bytes,bytearray,memoryview)):
  b=bytes(obj)
  try:s=b.decode()
  except UnicodeError:return {'bytes':len(b),'prefix_hex':b[:min(100,cap//2)].hex()}
  return cut(s,cap)
 if isinstance(obj,str):return cut(obj,cap)
 if isinstance(obj,dict):return {k:simplify(v,max(170,cap//max(1,len(obj)))) for k,v in list(obj.items())[:24]}
 if isinstance(obj,(list,tuple)):return [simplify(v,max(130,cap//max(1,len(obj)))) for v in obj[:18]]+([{'array_tail_omitted':len(obj)-18}] if len(obj)>18 else [])
 return obj
def cut(s,cap):return s if len(s)<=cap else s[:cap]+f' … [{len(s)} chars total]'
f=Path('/tests/expected.json');g=json.loads(f.read_bytes() if f.is_file() else gzip.decompress(Path('/tests/expected.json.gz').read_bytes()))
random.seed(938471);cards=[]
for i,c in enumerate(cases.cases()):
 cards.append({'case_index_zero_based':i,'name':c.get('name',''),'initial_files':simplify(c.get('files',{}),1400),'steps':[{'arguments':s.get('args',[]),'stdin':simplify(s.get('stdin',''),750),'rc':s.get('rc',0),'comparison':{'stdout':s.get('out','json'),**s.get('check',{})},'corresponding_captured_observations':simplify(o,1600)} for s,o in zip(c['steps'],g[i])]})
 assert len(cards)==i+1
assert len(g)==len(cards)
print(json.dumps(cards,ensure_ascii=True))
PY
cat > manual_review.py <<'PY'
"""Join actual commands with their paired captured behavior before independent contract review; correct after review."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,gzip,time,os,subprocess,tempfile,shutil,random,traceback,sys
from pack import R,dg,write
from sample import read,stats
from api import chat
from revise import rotate
D=R/'spec2';C=R/'cards';D.mkdir(exist_ok=True);C.mkdir(exist_ok=True)
def proc(p):
 n=p.name;o=C/(n+'.json')
 if o.exists():return read(o,[])
 r=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--read-only','--pids-limit','64','--tmpfs','/tmp:size=48m','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(p/'tests')+':/tests:ro','-v',str(R/'carddump.py')+':/cards.py:ro','python:3.12-slim-bookworm','python3','-B','/cards.py'],capture_output=True,timeout=32)
 if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-400:])
 j=json.loads(r.stdout);write(o,json.dumps(j));return j
def inputs(p):
 t=(p/'instruction.md').read_text();ref=(p/'solution/solve.sh').read_text()
 c=(p/'tests/cases.py').read_text();cards=proc(p);d=(p/'tests/verify.py').read_text()
 ex='\n'.join(str(f.relative_to(p))+'\n'+f.read_text(errors='replace')[:4500] for f in sorted((p/'environment/work').rglob('EXAMPLE.md')))
 return t,ref,c,cards,d,ex
def audited(n,h):
 p=R/'cand'/n
 try:
  t,ref,c,cards,dr,ex=inputs(p)
  user='Worker ticket:\n'+t+'\nPublic worked example instructions:\n'+ex+'\nActual reference executable:\n'+ref+'\nCase enumerator:\n'+c+'\nVerifier comparison and environment:\n'+dr
  compact=json.dumps(cards,ensure_ascii=True,separators=(',',':'))
  if len(compact)>105000:
   compact='All cases, smaller per-case excerpts:\n'+'\n'.join(json.dumps(a)[:min(2000,95000//len(cards))] for a in cards)
  user+='\nActual records, with each command and its OWN corresponding captured observations. Preview fields indicate omitted tails, not missing values.\n'+compact
  # Typical source + cards are below 35k tokens; avoid over-context for unusually verbose fixtures.
  if len(user)>190000:user=user[:185000]+'\n[material truncated; do not infer contradictions from absent detail]'
  msg="""Act as an independent maintainer auditing an original terminal engineering ticket. The acceptance question is exclusively whether a competent worker can infer every nonstandard tested observable from the ticket and its explicitly mentioned public docs, without seeing the private implementation or fixtures. Analyze the full program, the case generator and the correctly matched execution cards. Identify each materially underspecified default, version/layout, order, units, indexing, rounding, boundary, field, conflict, error/exit or lifecycle behavior the actual cases exercise. Compare real worked examples. The golden outputs were captured from this reference on these same cases; be careful to pair each with its own inputs and do not hallucinate values from an adjacent case. - Correct strictness: unspecified behavior on inputs excluded by the ticket or never exercised is not automatically a defect. A named standard can supply ordinary behavior. Equivalent JSON formatting is accepted. Don't invent scope. - If there is a concrete defect: give at most 7 terse grounded issues. For each identify affected case or actual code clause, the two plausible outcomes or true contradiction, AND an exact user-facing clarification grounded in the implementation. For implementation or test bugs label those rather than ratifying an obviously wrong domain promise. - If unambiguous as written return true. JSON only {"ok":true|false,"issues":[{"kind":"prose|test|implementation","where":"case or code","reason":"concrete differing outcomes","fix":"precise normative rule"}],"hard":1..5,"mechanism":"how to implement the real job","checked":"one disputed choice you traced to the stated contract"}. No code changes or attempt to solve."""
  s,*_=chat([dict(role='system',content=msg),dict(role='user',content=user)],'d',4700,.18,False,json_mode=True)
  j=json.loads(s);assert type(j.get('ok'))==bool and isinstance(j.get('issues'),list);j['ok']=not j['issues'] and j['ok']
  j.update(hash=h,cards=len(cards),screen='paired-case-and-source')
  if dg(p)!=h:return
  write(D/(n+'.json'),json.dumps(j));print(time.strftime('%H:%M:%S'),'audit',n,j['ok'],len(j['issues']),flush=True)
 except Exception as e:print('card review error',n,str(e)[:170],flush=True)
def fix(n,h,issues):
 p=R/'cand'/n;st=read(R/'stats'/(n+'.json'));t,ref,c,cards,d,ex=inputs(p)
 try:
  if not issues or dg(p)!=h:return
  msg="""You are the maintaining engineer revising this CLI ticket. A forensic reader found alleged discrepancies. Independently verify each against the precise reference and *matching* scenario inputs/outputs. Fix real underspecification in a complete stand-alone professional Markdown ticket, using exact schemas, edge conventions, command syntax and file paths; preserve all correct existing requirements, output files and worked example references. Do not copy code, embed fixture-specific answers, mention tests/private files, limit the domain merely to the worked examples, or invent extra choices. Prefer short exact tables/clauses to duplicating a whole specification. If an alleged issue is actually an implementation or fixture bug that would require changing an established explicit requirement, return JSON {"action":"needs-code","reason":"why"}. If the claim is false, return {"action":"unchanged","reason":"specific execution or clause proving it"}. If revising, return {"action":"replace","instruction":"the FULL revised ticket including all path and acceptance details","changes":["brief description"]}. No other output."""
  mat='Ticket:\n'+t+'\nClaims to investigate:\n'+json.dumps(issues)+'\nReference:\n'+ref+'\nCases:\n'+c+'\nCase cards:\n'+json.dumps(cards)[:69000]+'\nComparison:\n'+d+'\nActual worked docs:\n'+ex
  s,*_=chat([dict(role='system',content=msg),dict(role='user',content=mat[:185000])],'d',17500,.20,False,json_mode=True)
  j=json.loads(s);act=j.get('action')
  w=R/'manual-resolution'/n;w.mkdir(exist_ok=True,parents=True);write(w/(h+'.json'),json.dumps({k:v for k,v in j.items() if k!='instruction'}))
  if act!='replace':return
  new=j['instruction'];assert 1200<len(new)<65000 and '/usr/local/bin/'+n in new and '/work/EXAMPLE.md' in new and new!=t
  for a in sorted((p/'environment/work').glob('case-*/EXAMPLE.md')):assert '/work/'+str(a.relative_to(p/'environment/work')) in new
  if dg(p)!=h:return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
   q=Path(tmp)/'revised';shutil.copytree(p,q);write(q/'instruction.md',new.rstrip()+'\n')
   if not rotate(p,q,h):return
  st.update(hash=dg(p),prior=h,manual_round=st.get('manual_round',0)+1,rev='paired-case-prose');write(R/'stats'/(n+'.json'),json.dumps(st));print(time.strftime('%H:%M:%S'),'fixed',n,flush=True)
 except Exception as e:print('full review repair error',n,str(e)[:160],flush=True)
def main():
 seen=set();rng=random.Random(715);pending={}
 with ThreadPoolExecutor(52) as ex:
  while not (R/'MANREVIEW_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;s=read(f);h=s.get('hash')
    if s.get('fam')!='manual' or not h or n in pending or not (R/'cand'/n).is_dir():continue
    q=read(D/f.name);cf=read(R/'confirm'/f.name);issues=[]
    if q.get('hash')!=h:
     key=(n,h,'card');fn=audited;args=(n,h);priority=1
    else:
     if q.get('ok')==False:issues+=q['issues']
     if cf.get('hash')==h and cf.get('ok')==False:issues+=cf.get('issues',[])
     if not issues or s.get('manual_round',0)>=3 or (R/'manual-resolution'/n/(h+'.json')).exists():continue
     key=(n,h,'fix');fn=fix;args=(n,h,issues);priority=3
    if key in seen:continue
    opts.append((priority+rng.random(),key,fn,args))
   opts.sort(key=lambda x:x[0],reverse=True)
   for _,k,fn,args in opts[:max(0,52-len(pending))]:seen.add(k);pending[k[0]]=ex.submit(fn,*args)
   time.sleep(3)
if __name__=='__main__':main()
PY
python3 -m py_compile manual_review.py carddump.py
python3 -u manual_review.py > logs/manual-review 2>&1