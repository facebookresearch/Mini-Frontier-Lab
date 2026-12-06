cat > exercise_more.py <<'PY'
"""Replay a portable agent artifact on a fresh deterministic stream from the unmodified public domain."""
import os,sys,traceback,json,random,time,signal
sys.path.insert(0,'/tests');import verify
fam=os.environ['FAMILY'];fam=fam[6:] if fam.startswith('field-') else fam
records=json.loads(os.environ['CASES'])
bad=[];done=0;start=time.monotonic()
for seed,lv in records:
 try:
  if fam in ('inv','codec','opt','sql','fast'):verify.one(seed,lv,capture=False,gold={})
  elif fam=='ps':verify.one_ps(seed,lv)
  elif fam=='xslt':verify.one_xslt(seed,lv)
  elif fam in ('compile','rpc','jq'):verify.one(seed,lv)
  else:raise ValueError(fam)
  done+=1
 except Exception as e:
  bad.append([seed,lv,(type(e).__name__+': '+str(e))[-340:]])
  if len(bad)>=3:break
 if time.monotonic()-start>42:break
print(json.dumps({'tested':done+len(bad),'passed':done,'mismatch':bad,'requested':len(records)}))
PY
cat > learner_diff.py <<'PY'
"""Recover direct file writes from real completed trajectories, verify them, then seek legal independent counterexamples."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import os,sys,hashlib,json,re,random,time,subprocess,tempfile,shutil,ast,traceback
from pack import R,dg,write
from sample import read
from blind import entry,probe
from revise import rotate
D=R/'learner';D.mkdir(exist_ok=True)
def artifact(j,ent):
 out=[]
 for m in j.get('messages',[]):
  for tc in m.get('tool_calls') or []:
   try:s=json.loads(tc['function']['arguments'])['command']
   except:continue
   lines=s.splitlines()
   for i,l in enumerate(lines):
    if not re.search(r'\b(?:cat|tee)\b',l) or '<<' not in l:continue
    hm=re.search(r"<<-?\s*['\"]?([A-Za-z_][A-Za-z0-9_]*)['\"]?",l);red=re.search(r"(?:>(?!>)|\btee\s+)\s*['\"]?((?:/work/|/usr/local/bin/|\./)?[A-Za-z0-9_.-]+)['\"]?",l)
    if not hm or not red or red.group(1).split('/')[-1]!=ent.split('/')[-1]:continue
    try:end=lines.index(hm[1],i+1)
    except:continue
    v='\n'.join(lines[i+1:end])+'\n'
    if len(v)>45 and v not in out:out.append(v)
 return out[::-1]
def exercise(p,fam,ent,a,rows):
 with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
  t=Path(tmp);e=t/'answer';write(e,a,0o755);name='diff-'+os.urandom(5).hex();img='rsi-task-'+dg(p/'environment')[:24]+':v1'
  cmd=['docker','run','--rm','--name',name,'--network','none','--read-only','--cpus','1','--memory','2g','--pids-limit','128','--tmpfs','/tmp:rw,exec,size=180m','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1','-e','FAMILY='+fam,'-e','CASES='+json.dumps(rows,separators=(',',':')),'-v',str(p/'tests')+':/tests:ro','-v',str(e)+':'+ent+':ro','-v',str(R/'exercise_more.py')+':/exercise.py:ro',img,'python3','-B','/exercise.py']
  try:r=subprocess.run(cmd,capture_output=True,timeout=72)
  except subprocess.TimeoutExpired:
   subprocess.run(['docker','rm','-f',name],capture_output=True);return {'state':'incomplete'}
  if r.returncode:return {'state':'invalid','stderr':r.stderr.decode(errors='replace')[-650:]}
  return json.loads(r.stdout.decode().splitlines()[-1])
def test(key,n,h,k,fam):
 snap=key.parent/'tasks'/n;td=key.parent/'out/run'/f'{n}--seed-{k}';traj=read(td/'trajectory.json');w=D/n/h/str(k);w.mkdir(parents=True,exist_ok=True)
 ent=entry(fam,n)
 if not ent:return
 try:
  arts=artifact(traj,ent)
  write(w/'extracted',str(len(arts)))
  if not arts:return
  v=None
  for a in arts[:2]:
   if ent.endswith('.py'):
    try:compile(a,ent,'exec')
    except:continue
   state,ev=probe(snap,a,ent)
   if state=='pass':v=a;break
  if v is None:write(w/'original.json',json.dumps(dict(pass_original=False,why='directly extractable file did not replay whole original verifier')));return
  write(w/'implementation',v)
  write(w/'original.json',json.dumps(dict(pass_original=True,provenance='actual tool call heredoc, independently reran original verifier successfully')))
  rng=random.Random(int(h[:12],16)^k^5642);rows=[]
  for i in range(50 if fam not in ('ps','opt','xslt','rpc','fast') else 24):
   level=1+i%(2 if fam.endswith('fast') else 4)
   rows.append([rng.randrange(1<<62),level])
  xx=exercise(snap,fam,ent,v,rows);write(w/'generalize.json',json.dumps(xx))
  if not xx.get('mismatch'):return
  publicref=(snap/'solution/solve.sh').read_text().split("<<'REFERENCE_END'\n",1)[1].split('\nREFERENCE_END\n',1)[0]
  rr=exercise(snap,fam,ent,publicref,[z[:2] for z in xx['mismatch']]);write(w/'comparison.json',json.dumps(rr))
  if rr.get('tested')==len(xx['mismatch']) and not rr.get('mismatch'):
   print(time.strftime('%H:%M:%S'),'confirmed fresh separation',n,k,xx['mismatch'][0][:2],flush=True)
 except Exception as e:write(w/'problem',str(e)[:650])
def modify(n,h):
 p=R/'cand'/n;st=read(R/'stats'/(n+'.json'))
 if st.get('hash')!=h or st.get('separation') or not p.is_dir():return
 rows=[]
 for f in (D/n/h).glob('*/comparison.json'):
  j=read(f);a=read(f.parent/'generalize.json')
  if a.get('mismatch') and not j.get('mismatch') and j.get('tested')==len(a['mismatch']):rows += [t[:2] for t in a['mismatch']]
 if not rows:return
 try:
  path=p/'tests/verify.py';s=path.read_text();groups=[]
  for var in ('SEEDS','STAGES'):
   m=re.search(r'(?m)^'+var+r'\s*=\s*(\[[^\n]*\])',s);assert m
   vals=ast.literal_eval(m[1]);groups.append(vals)
  orig=len(groups[0])
  for seed,lv in rows:
   if seed not in groups[0]:groups[0].append(seed);groups[1].append(lv)
  assert len(groups[0])>orig
  for var,vals in zip(('SEEDS','STAGES'),groups):s=re.sub(r'(?m)^'+var+r'\s*=\s*\[[^\n]*\]',var+' = '+repr(vals),s,count=1)
  with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
   d=Path(tmp)/'strengthened';shutil.copytree(p,d);write(d/'tests/verify.py',s)
   # An extra supported instance adds no new semantics. Explicitly restate full profile scope already in ticket.
   write(d/'instruction.md',(d/'instruction.md').read_text().rstrip()+'\n\nThe supplied examples illustrate the interface. The same acceptance rule applies across the entire supported input profile, including combinations of the illustrated features.\n')
   if not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,prior=h,separation=len(groups[0])-orig,rev='covered-legal-combination');write(R/'stats'/(n+'.json'),json.dumps(st));v=read(R/'probe'/(n+'.json'))
  if v.get('hash')==h:v.update(hash=nh,carried_from=h,added_ref_checks=len(rows));write(R/'probe'/(n+'.json'),json.dumps(v))
  print(time.strftime('%H:%M:%S'),'broadened',n,len(rows),flush=True)
 except Exception as e:print('separation apply',n,str(e)[:150],flush=True)
def main():
 done=set();pend={};rng=random.Random(732)
 with ThreadPoolExecutor(8) as ex:
  while not (R/'LEARNER_STOP').exists():
   pend={k:f for k,f in pend.items() if not f.done()};opts=[]
   for key in (R/'studies').glob('s*/key.json'):
    for n,info in read(key).items():
     h=info['hash'];fam=read(R/'stats'/(n+'.json')).get('fam','')
     if fam.removeprefix('field-') not in ('codec','inv','opt','fast','sql','ps','xslt','compile','rpc','jq'):continue
     for k in info.get('seeds',range(1,info['k']+1)):
      q=(n,h,k);w=D/n/h/str(k)
      if q in done or (w/'extracted').exists():continue
      j=read(key.parent/'out/run'/f'{n}--seed-{k}'/'result.json')
      if j.get('category')!='resolved':continue
      opts.append((rng.random()+.3*(fam not in ('codec','inv')),q,key,fam))
   opts.sort(reverse=True)
   for _,q,key,fam in opts[:max(0,8-len(pend))]:done.add(q);pend[q]=ex.submit(test,key,*q,fam)
   for f in D.glob('*/*/*/comparison.json'):modify(f.parents[2].name,f.parents[1].name)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile learner_diff.py exercise_more.py
python3 -u learner_diff.py > logs/learner 2>&1