cat > /tmp/lab/witness_in.py <<'PY'
"""Exercise only the archived program on a legal, bounded transaction; reproduce one contested observable."""
from pathlib import Path
import json,sys,base64,os
sys.path.insert(0,'/tests');import verify
proposal=json.loads(Path('/proposal').read_bytes());f=proposal['transaction']
def payload(x):
 if isinstance(x,str):return x
 if set(x)=={'json'}:return json.dumps(x['json'],ensure_ascii=False)
 if set(x)=={'base64'}:return base64.b64decode(x['base64'],validate=True)
 raise ValueError('unrecognized fixture payload')
fs={}
for k,v in f.get('files',{}).items():
 p=Path(k);assert not p.is_absolute() and '..' not in p.parts and p.parts and len(k)<=190;fs[k]=payload(v)
s=[]
for step in f['steps']:
 assert len(step.get('args',[]))<=45 and all(type(a)==str and len(a)<3000 for a in step.get('args',[]))
 s.append(dict(args=step.get('args',[]),stdin=payload(step.get('stdin',''))))
assert 1<=len(s)<=6 and len(fs)<=40 and sum(len(a) for a in fs.values())<180000
verify.stage(True);obs=verify.run(dict(files=fs,steps=s),True);sel=proposal['select'];rec=obs[sel['step']];field=sel['field']
if field=='exit':value=rec[0]
elif field=='exists':value=sel['name'] in rec[2]
else:
 val=rec[1] if field=='stdout' else rec[2][sel['name']]
 if val[0]=='json':value=json.loads(val[1])
 elif val[0]=='json-lines':value=[json.loads(z) for z in val[1]]
 elif val[0]=='text':value=val[1]
 elif val[0]=='bytes':value=val[-1]
 else:value=list(val)
 for k in sel.get('path',[]):value=value[k]
op=sel.get('op','value')
if op=='length':value=len(value)
elif op=='contains':value=sel['needle'] in value
assert len(json.dumps(value))<25000
print(json.dumps(dict(value=value,exits=[a[0] for a in obs])))
PY
cat > /tmp/lab/witness_qa.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,re,sys,time,json,tempfile,subprocess,random
from pack import R,write,dg
from sample import read
from api import chat
from release_review import material
D=R/'witness-check';D.mkdir(exist_ok=True)
def run(n,h,dr,fam):
 p=R/'cand'/n;w=D/n;w.mkdir(exist_ok=True);out=w/(h+'-'+dr+'.json');source=read(R/dr/(n+'.json'));st=read(R/'stats'/(n+'.json'))
 try:
  msg="""You are investigating a *specific earlier reviewer's allegation*, not inventing a new test. The legacy utility is a benign local deterministic data processor, and is available to run. Select the strongest actual disagreement in the review that can be illustrated by a very small entirely valid field workflow. Produce an input and TWO DIFFERENT, concrete predictions (as JSON values) for one observable: what the quoted WORKER-FACING prose unambiguously predicts, and what reading the shipped implementation predicts. Trace it yourself. Only actual quotable prose + observable behavior; if allegations point to no contradiction, correct behavior, ignored stderr/formatting, absent files in an excerpt, or would require impractical transactions, return {"action":"no_witness","reason":"specific reason"}. Otherwise JSON only: {"action":"try","quote":"verbatim substring of instruction.md or public field guide","reason":"different interpretation and how it affects the selected observable","transaction":{"files":{"relative_name":"text, or an object with only key json holding a JSON value, or key base64 holding legal binary bytes"},"steps":[{"args":["individual","arguments"],"stdin":"optional text"}]},"select":{"step":0,"field":"exit|stdout|file|exists","name":"file for file/exists only","path":["JSON keys or integer indices when needed"],"op":"value|length|contains","needle":"only for contains"},"prose_predicts":value,"release_predicts":different_value}. For a text stdout it is the string without trailing LF; JSON output/file is parsed first. 'exists' selects a boolean for working-tree entry. No code, external commands, networking, special devices, secrets, filesystem traversal or unsafe inputs. Do not supply a deliberately malformed record when the disputed rule concerns valid input. Use actual supported syntax. Return one transaction or no witness."""
  prose='\n'.join(q.read_text() for q in [p/'instruction.md',p/'environment/work/FIELD_GUIDE.md',p/'environment/work/RELEASE.md'] if q.is_file())
  body='Findings to check (some earlier reviews have been demonstrably false):\n'+json.dumps(source)[:9500]+'\n'+material(p)[:110000]
  res,*_=chat([dict(role='system',content=msg),dict(role='user',content=body)],'d',3200,.17,False,json_mode=True);j=json.loads(res)
  if j.get('action')=='no_witness':write(out,json.dumps(dict(hash=h,state='no_witness',reason=j.get('reason','')[:650])));return
  assert j.get('action')=='try' and len(j['quote'])>12 and j['quote'] in prose and j['prose_predicts']!=j['release_predicts'],'no grounded, different predictions'
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   t=Path(td);f=t/'input';write(f,json.dumps(j));test=p/'tests';cmd=['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--pids-limit','90','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(test)+':/tests:ro','-v',str(f)+':/proposal:ro','-v',str(R/'witness_in.py')+':/witness.py:ro','lab-portable','python3','-B','/witness.py'];r=subprocess.run(cmd,capture_output=True,timeout=70)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-380:])
   actual=json.loads(r.stdout);v=actual['value']
  state='matches_release_prediction' if v==j['release_predicts'] else 'matches_prose_prediction' if v==j['prose_predicts'] else 'matches_neither'
  vote='unreviewed'
  if state=='matches_release_prediction':
   # A different model judges whether the text actually commits to the alleged prediction on precisely this input.
   qm='Does the worker-facing quote, in full context, really require the alleged result on THIS valid input? The old executable was actually run; the report includes the result. Independently derive the expected observation from the visible words. Only call it a demonstrated prose error if both the quote and the measured observable unambiguously conflict on the same case and the input is within scope. Otherwise explain why the inference is unsound. Return JSON {"decision":"confirmed|not_confirmed","why":"precise explanation"}; no new examples.'
   q,*_=chat([dict(role='system',content=qm),dict(role='user',content=prose+'\nProposed interpretation and workflow:\n'+json.dumps(j)+'\nMeasured deployed-release output projection:\n'+json.dumps(actual))],'q',1400,.1,False,json_mode=True);ad=json.loads(q);vote=ad.get('decision','unknown');j['independent_check']=ad
  if dg(p)!=h:return
  write(out,json.dumps(dict(hash=h,state=state,decision=vote,actual=actual,proposal=j)));print(time.strftime('%H:%M:%S'),n,dr,state,vote,flush=True)
 except Exception as e:write(out,json.dumps(dict(hash=h,state='not_reproduced',error=str(e)[:350])));print('operational witness unavailable',n,str(e)[:130],flush=True)
def main():
 seen=set();pd={};rng=random.Random(652)
 with ThreadPoolExecutor(18) as ex:
  while not (R/'WITNESS_STOP').exists():
   pd={k:f for k,f in pd.items() if not f.done()};opts=[]
   for dr in ['portqa','audit2']:
    for f in (R/dr).glob('*.json'):
     j=read(f);n=f.stem;h=j.get('hash');st=read(R/'stats'/f.name);k=n,h,dr
     if st.get('fam') not in ('archive','repo') or not h or st.get('hash')!=h or j.get('ok') is not False or k in seen or (D/n/(h+'-'+dr+'.json')).is_file():continue
     opts.append((rng.random()+.8*(dr=='portqa'),k,st['fam']))
   for _,k,fam in sorted(opts,reverse=True)[:max(0,18-len(pd))]:seen.add(k);pd[k]=ex.submit(run,*k,fam)
   time.sleep(6)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u witness_qa.py > logs/witness 2>&1