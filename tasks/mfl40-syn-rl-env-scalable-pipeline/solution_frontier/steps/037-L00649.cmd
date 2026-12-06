cat > /tmp/lab/prompts/auditor <<'EOF'
Audit a real offline Harbor engineering task. You see all delivered files or exact copies and bounded previews of large examples. The worker sees instruction.md AND every environment/work file, including explicitly normative public semantics and profiles; the worker cannot see solution or tests. The judge asks if the tests, their data or reference solution require anything the instruction contradicts or leaves unstated. Where reasonable engineers could choose differently there must be an unambiguous answer in the instruction or its explicitly referenced public specification. Standard conventions can go unsaid. Look for a CONCRETE contradiction, not imaginary malicious submissions or alternative behaviors outside the announced input population. Check:
- Map tests' actual domain, seeds/scales, comparison, interface, resource budgets, data shape and normalization to public statements and shipped dependencies. Can outputs complying with the stated spec fail? Can a *correctly formed* generated instance be impossible, or a valid solution be arbitrarily rejected? Don't require the private seeds themselves to be public.
- Cross-read EVERY descriptive claim, field name and constraint in the prose against public code and examples (code precedence doesn't excuse a factual contradiction). Check reference computations for genuine disagreement on the supported data. A normative public predicate/writer/forward function is a complete definition of its detailed choices; no need to repeat it all in English. Look for domain-specific faults, degeneracies, ordering/gauge, Python JSON type conversion, unreachable or noninvertible branches, or a sample not meeting the predicate. Small alone is not an error.
- Are all required files named and dependencies pinned? The python image and standard library suffice for stdlib code. Black-box harness measures behavior, not implementation spelling.
- Separately rate implementation difficulty in this exact environment, including whether a simple wrapper/import can pass; do NOT invent spec issues due to likely ease. Rate hard from 1 (simple) to 5 (very involved).
Think through at least one specific tricky operation in the actual files. Return ONLY JSON {"ok":true|false,"hard":1..5,"issue_kind":"none|prose|generator|implementation|checker|mixed","issues":["specific demonstrated issue or counterexample including files/fields"],"mechanism":"the specific algorithmic bottleneck in 4 to 12 words","evidence":"one short sentence about the concrete boundary checked"}. Only reject for material contradictions or underspecification, incorrect oracle/generator, or missing outputs/dependencies. Don't reject just for not testing every possible seed.
EOF
cat > /tmp/lab/audit.py <<'PY'
from pathlib import Path
import os,json,sys,re,time,shutil,random,traceback
from concurrent.futures import ThreadPoolExecutor
from api import chat
from pack import dg
R=Path('/tmp/lab')
def material(p):
 out=[]
 def f(file):
  if file.suffix=='.bin':s='(binary; hex prefix) '+file.read_bytes()[:160].hex()
  else:s=file.read_text()
  if file.name in ('example.json','example-result.json') and len(s)>2500:s=s[:2000]+f' ... (example preview; {len(s)} chars)'
  if len(s)>65000:s=s[:63000]+f' ... (file {len(s)} chars)'
  return s
 files=[p/'instruction.md',*sorted((p/'environment').rglob('*')),*sorted((p/'solution').rglob('*')),p/'tests/test.sh',p/'tests/verify.py',p/'task.toml']
 if (p/'tests/expected-digests.json').exists():files.append(p/'tests/expected-digests.json')
 for d in files:
  if d.is_file():out.append(str(d.relative_to(p))+':\n'+f(d))
 for d in (p/'tests/spec').glob('*'):
  if d.is_file():
   same=(p/'environment/work'/d.name).exists() and (p/'environment/work'/d.name).read_bytes()==d.read_bytes()
   out.append(str(d.relative_to(p))+(': identical to public environment/work/'+d.name if same else ':\n'+f(d)))
 # Other methods may include extra code artifacts.
 other=[f for f in sorted((p/'tests').rglob('*')) if f.is_file() and f not in files and 'spec' not in f.relative_to(p).parts]
 for d in other:out.append(str(d.relative_to(p))+':\n'+f(d))
 return '\n\n'.join(out)
def read(p,fallback={}):
 try:return json.loads(p.read_text())
 except Exception:return fallback
def getjson(s):
 try:return json.loads(s)
 except Exception:
  obj=None
  for m in re.finditer(r'\{',s):
   try:
    v,n=json.JSONDecoder().raw_decode(s[m.start():])
    if type(v)==dict and 'ok' in v:obj=v
   except Exception:continue
  if obj is None:raise ValueError('malformed response '+s[-200:])
  return obj
def work(p,h,engine='d',store='qa'):
 try:
  t=time.time();msg=material(p)
  s,reason,u,_=chat([dict(role='system',content=(R/'prompts/auditor').read_text()),dict(role='user',content=msg)],engine,7400,.15,True,budget=3500)
  q=getjson(s);assert type(q['ok'])==bool and type(q['hard'])==int
  q.update(hash=h,seconds=round(time.time()-t),tokens=u.get('completion_tokens'))
  tmp=R/store/(p.name+'.tmp');tmp.write_text(json.dumps(q));tmp.replace(tmp.with_suffix('.json'))
  print(time.strftime('%H:%M:%S'),p.name,q['ok'],q['hard'],str(q.get('issues'))[:240],flush=True)
 except Exception as e:print('audit error',p.name,str(e)[:180],flush=True)
def main():
 workers=int(sys.argv[1]) if len(sys.argv)>1 else 44;engine=sys.argv[2] if len(sys.argv)>2 else 'd';store=sys.argv[3] if len(sys.argv)>3 else 'qa'
 (R/store).mkdir(exist_ok=True);pending={};rng=random.Random(154)
 with ThreadPoolExecutor(workers) as ex:
  while not (R/'AUDIT_STOP').exists():
   pending={n:f for n,f in pending.items() if not f.done()}
   opts=[]
   for p in (R/'cand').iterdir():
    st=read(R/'stats'/(p.name+'.json'))
    h=st.get('hash')
    if not h or (p.name,h) in pending or read(R/store/(p.name+'.json')).get('hash')==h:continue
    opts.append((rng.random(),p,h))
   opts.sort(key=lambda t:t[0]);cap=workers
   for _,p,h in opts[:max(0,cap-len(pending))]:pending[p.name,h]=ex.submit(work,p,h,engine,store)
   time.sleep(2.5)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u audit.py 58 > logs/qa 2>&1