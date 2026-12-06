cat > /tmp/lab/modwrite.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import ast,re,sys,os,time,random,json
from api import chat
from author import R,deny
from pack import sections
M=R/'modules';M.mkdir(exist_ok=True)
def code(text,want):
 snippets=re.findall(r'```(?:python3?|py)?[ \t]*\n(.*?)\n\s*```',text,re.S|re.I)+[text.strip()]
 for m in re.finditer(r'(?m)^(?:from |import |def |# |""")',text):
  if len(snippets)>16:break
  v=text[m.start():].strip().split('```')[0]
  snippets.append(v.strip())
 for s in sorted(set(snippets),key=len,reverse=True):
  try:
   t=ast.parse(s)
   if any(isinstance(x,ast.FunctionDef) and x.name==want for x in t.body):return s.strip()+'\n'
  except Exception:pass
 return None
def ask(prompt,body,cap=11500,think=False):
 s,reason,u,_=chat([dict(role='system',content=prompt),dict(role='user',content=body)],'d',cap,.55,think,budget=2200)
 return s
def doc(c):
 t=ast.parse(c);f=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='compute');words=[ast.get_docstring(t),ast.get_docstring(f)];return '\n\n'.join(x for x in words if x)
def run(x,fromraw=False):
 fam,nm,idea=x;dest=R/'raw'/(nm+'.txt');meta=R/'work'/(nm+'.info')
 md=M/nm;md.mkdir(exist_ok=True)
 if (R/'cand'/nm).exists():return
 if meta.exists() and json.loads(meta.read_text()).get('fam')!=fam:return
 try:
  raw=dest.read_text() if fromraw and dest.exists() else ''
  sec=sections(raw);src=sec.get('CONTRACT') or code(raw,'compute')
  if (md/'semantics.py').exists():src=(md/'semantics.py').read_text()
  system=(R/'prompts'/fam).read_text()
  if not src or not code(src,'compute'):
   intro=system.split('=== OVERVIEW ===')[0];rules=system.split('=== CONTRACT ===')[1].split('=== PROFILE ===')[0]
   for attempt in range(2):
    text=ask("Write ONLY one complete Python 3.12 module, no other sections, no markdown/prose before or after the code.\n"+intro+'\n'+rules,
        f"Technical seed: {idea}\nCreate a substantial entire production calculation. If the seed names a narrow primitive, use it INSIDE a realistic end-to-end transformation: at least three substantive dependent domain algorithms, not extra fields or arbitrary stages. Aim for 110–220 nonblank lines using multiple reusable helper functions. Include a module-level docstring explaining input layout, structural promises, output shape and scope. You are implementing an exact workstation model, not its target-language port. End with a working compute(job).",15000,attempt==1)
    src=code(text,'compute')
    if src:break
  if not src:raise ValueError('no complete public computation')
  src=code(src,'compute')
  if not src:raise ValueError('not python')
  (md/'semantics.py').write_text(src)
  prof=sec.get('PROFILE') or code(raw,'make')
  if (md/'profiles.py').is_file():prof=(md/'profiles.py').read_text()
  if not prof or not code(prof,'make'):
   sysprof="You write ONE complete Python module for generating varied valid inputs to an exact executable specification. Output only raw Python source, no other artifacts. "+system.split('=== PROFILE ===')[-1]
   text=ask(sysprof,'Here is the ACTUAL public calculation. Infer every field, allowed case and precondition from this code. Generate diverse valid jobs, including at least 5 targeted interaction patterns selected by seed modulo a small number. Choose sizes such that the native target can process every case, smaller than 100KB per input. Do not import the reference or compute expected results.\n'+src,7500,False)
   prof=code(text,'make')
  if not prof:raise ValueError('no profile')
  (md/'profiles.py').write_text(prof)
  overview=sec.get('OVERVIEW','')
  if not overview or len(overview)<150:
   base=doc(src)
   if len(base)>240 and len(base)<3600:overview='# '+nm.replace('-',' ').title()+'\n\n'+base
   else:
    overview=ask("Write a short precise engineering work ticket introduction of 120–220 words in Markdown. Use a descriptive title, real application, exact input fields/layout and what output represents as evidenced by source. Do not mention fixtures, generation, benchmarks, judges, tests, or the analyst's implementation strategy. Do not invent numeric guarantees or example values. No CLI details: interface is appended. No prose about how you wrote the ticket.",'Target device: '+('native print system PostScript procedure' if fam=='ps' else 'a jq filter in a batch pipeline')+'\nAuthoritative public Python model:\n'+src+'\nTypical producer (private; do not mention):\n'+prof[:7500],1600)
  nr='=== OVERVIEW ===\n'+overview.strip()+'\n=== CONTRACT ===\n'+src+'\n=== PROFILE ===\n'+prof.strip()+'\n'
  if len(overview)<80:raise ValueError('missing overview')
  if not meta.exists():meta.write_text(json.dumps(dict(slug=nm,fam=fam,idea=idea,method='independent-modules')))
  tmp=dest.with_suffix('.modules');tmp.write_text(nr);tmp.replace(dest)
  (md/'ok').touch();print(time.strftime('%H:%M:%S'),fam,nm,src.count('\n'),flush=True)
 except Exception as e:(md/'error').write_text(str(e));print('module fail',fam,nm,str(e)[:180],flush=True)
def main():
 fams=sys.argv[1].split(',');j=int(sys.argv[2]);seen=set();pending=set();rng=random.Random(2459);rescue='rescue' in sys.argv
 with ThreadPoolExecutor(j) as ex:
  while not (R/'MOD_STOP').exists():
   pending={v for v in pending if not v.done()}
   opts=[]
   if rescue:
    for p in (R/'err').glob('*.txt'):
     ip=R/'work'/(p.stem+'.info')
     try:info=json.loads(ip.read_text())
     except:continue
     if info['fam'] in fams and not (R/'cand'/p.stem).exists():opts.append((info['fam'],p.stem,info['idea']))
   else:
    for p in (R/'extra').glob('*.json'):
     try:opts.extend(x for x in json.loads(p.read_text()) if x[0] in fams)
     except:pass
   rng.shuffle(opts)
   for x in opts:
    if len(pending)>=j:break
    f,n,v=x
    if n in seen or (M/n/'ok').exists() or not re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',n) or deny.search(n+' '+v):continue
    if not rescue and (R/'work'/(n+'.info')).exists():continue
    seen.add(n);pending.add(ex.submit(run,x,rescue))
   time.sleep(3)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u modwrite.py ps 23 rescue > logs/psmod 2>&1