cat > /tmp/lab/manual_codefix.py <<'PY'
"""Repair an oracle, not its stated law: simulate the identical scenarios again and require an independent witness."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,re,sys,tempfile,random,shutil,json,gzip,hashlib,traceback
from pack import R,dg,write
from sample import read,stats
from manual_lane import pkg
from manual_review import inputs
from api import chat
from revise import rotate
D=R/'manual-codefix';D.mkdir(exist_ok=True)
def gold(d):
 a=d/'expected.json';return json.loads(a.read_bytes() if a.is_file() else gzip.decompress((d/'expected.json.gz').read_bytes()))
def valid(g,c,ix):
 v=g[ix[c['case']]][int(c.get('step',0))]
 try:
  for k in c['at']:v=v[k]
 except (KeyError,IndexError,TypeError):return c['op']=='absent'
 return len(v)==c['value'] if c['op']=='length' else v==c['value'] if c['op']=='equal' else False
def task(n,h,findings,force=None):
 p=R/'cand'/n;st=read(R/'stats'/(n+'.json'));w=D/n/h;w.mkdir(parents=True,exist_ok=True)
 if st.get('hash')!=h or not p.is_dir():return
 try:
  t,ref,cas,cards,driver,ex=inputs(p);key=ref.index("<<'RSI_PROGRAM_EOF'\n")+len("<<'RSI_PROGRAM_EOF'\n");prog=ref[key:].split('\nRSI_PROGRAM_EOF',1)[0]+'\n'
  if force:j=force
  elif (w/'proposal.json').is_file():j=read(w/'proposal.json')
  else:
   msg="""Fix a substantiated defect in the private computed reference of a valid original Linux task, preserving the worker's explicit engineering requirements. We will not alter cases, comparison modes, constraints or wording to fit an incorrect program. Read actual inputs, paired outputs and ticket. If facts do not establish a real error in the program, or the requirement itself is ambiguous, return {\"action\":\"withhold\",\"why\":\"reason\"}. Else return JSON {\"action\":\"fix\",\"why\":\"rule and counterexample\",\"edits\":[{\"old\":\"exact complete uniquely occurring Python source substring, not a shell file\",\"new\":\"replacement\"}],\"checks\":[{\"case\":\"exact fixture name\",\"step\":0,\"at\":[\"stdout\",\"key\",0],\"op\":\"equal|length|absent\",\"value\":\"exact independently derived expected value as its native JSON type, integer for length\"}]}. The at path descends through the observed mapping e.g. [\"stdout\",\"log\",0,\"index\"] or [\"out.json\",\"total\"]. Provide at least one specific expected result that the old code fails and corrected code passes, derived from the stated rule and a real example; at most six edits. No memorized cases or weakening acceptance. Fix the underlying cause on the whole supported input scope. Do not pretend missing bytes in a preview are absent."""
   mat='Ticket:\n'+t+'\nActual Python reference source:\n'+prog+'\nFindings:\n'+json.dumps(findings)+'\nActual paired case observations:\n'+json.dumps(cards)[:80000]+'\nCases:\n'+cas[:30000]
   out,*_=chat([dict(role='system',content=msg),dict(role='user',content=mat)],'d',6200,.15,True,budget=1000,json_mode=True);j=json.loads(out)
  write(w/'proposal.json',json.dumps(j))
  if j.get('action')!='fix':return
  assert 1<=len(j['edits'])<=7 and j['checks'];old=prog
  for e in j['edits']:
   assert len(e['old'])>=8 and prog.count(e['old'])==1,'edit not unique';prog=prog.replace(e['old'],e['new'],1)
  assert prog!=old;compile(prog,n,'exec')
  idx={c['name']:i for i,c in enumerate(cards)};before=gold(p/'tests')
  assert any(not valid(before,ck,idx) for ck in j['checks']),'no demonstrated old contradiction'
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='referencefix-') as td:
   wd=Path(td);d=wd/'task';shutil.copytree(p,d);pr=wd/'fixed.py';write(pr,prog,0o755)
   cap=pkg.run_capture(d/'tests',pr,n,timeout=160);new=cap['expected']
   assert len(new)==len(before) and all(valid(new,c,idx) for c in j['checks']),'did not restore independently derived observable'
   changed=[c['name'] for a,b,c in zip(before,new,cards) if a!=b];assert changed
   write(d/'solution/solve.sh',pkg.solve_sh(n,prog),0o755)
   test=d/'tests';(test/'expected.json.gz').unlink(missing_ok=True);(test/'expected.json').unlink(missing_ok=True)
   payload=json.dumps(new,ensure_ascii=True,indent=1,allow_nan=False).encode()+b'\n'
   if len(payload)>400000:(test/'expected.json.gz').write_bytes(gzip.compress(payload,mtime=0))
   else:(test/'expected.json').write_bytes(payload)
   # Rebuild worked observations from the same scenario index and new source, preserving the public paths.
   pub=d/'environment/work';shutil.rmtree(pub);pub.mkdir()
   pkg.make_example(pub,n,cap['demo'],new[0])
   for k,(idx0,ex0) in enumerate(cap.get('small',[]),1):
    sub=pub/f'case-{k}';pkg.make_example(sub,n,ex0,new[idx0]);doc=(sub/'EXAMPLE.md').read_text().replace('/work/example','/work/case-'+str(k)+'/example');write(sub/'EXAMPLE.md',doc)
   assert (p/'tests/cases.py').read_bytes()==(d/'tests/cases.py').read_bytes() and (p/'tests/verify.py').read_bytes()==(d/'tests/verify.py').read_bytes()
   (d/'instruction.md').touch()
   if dg(p)!=h or not rotate(p,d,h):return
  nh=dg(p);st.update(hash=nh,prior=h,oracle_repairs=st.get('oracle_repairs',0)+1,rev='independently-derived-observable');write(R/'stats'/(n+'.json'),json.dumps(st))
  write(w/'measured.json',json.dumps(dict(new_hash=nh,changed_cases=changed,same_scenario_source=True,independent_checks=j['checks'])))
  print(time.strftime('%H:%M:%S'),'corrected oracle',n,len(changed),changed[:3],flush=True)
 except Exception as e:write(w/'error',traceback.format_exc()[-1250:]);print('code repair not demonstrated',n,str(e)[:170],flush=True)
def main():
 seen=set();pending={};rng=random.Random(151)
 with ThreadPoolExecutor(25) as ex:
  while not (R/'CODEFIX_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};options=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);h=st.get('hash');n=f.stem
    if st.get('fam')!='manual' or st.get('oracle_repairs',0)>=2 or (n,h) in seen or n in pending or (D/n/h/'measured.json').is_file():continue
    j=read(R/'resolution'/n/(h+'-spec2.json'));q=read(R/'confirm'/f.name)
    if j.get('decision')=='code' or q.get('hash')==h and q.get('kind')=='code':options.append((rng.random(),n,h,j or q))
   for _,n,h,j in sorted(options)[:max(0,25-len(pending))]:seen.add((n,h));pending[n]=ex.submit(task,n,h,j)
   time.sleep(4)
if __name__=='__main__':
 if 'raft' in sys.argv:
  n='raft-checkpoint-replay';st=read(R/'stats'/(n+'.json'));h=st['hash']
  task(n,h,{},dict(action='fix',why='Absolute Raft log position is the included snapshot index plus one for the first retained element; the old gold contains duplicate absolute index 1 after a conflicting append.',edits=[dict(old='start = max(index - self.snapshot.last_included_index, 0)',new='start = max(index - self.snapshot.last_included_index - 1, 0)')],checks=[dict(case='truncation_conflict',step=0,at=['stdout','log'],op='equal',value=[dict(index=1,term=2,command='c'),dict(index=2,term=2,command='d')])]))
 else:main()
PY
cd /tmp/lab && python3 - <<'PY'
from pathlib import Path
f=Path('manual_review.py');s=f.read_text().replace("if o.exists():return read(o,[])","sig=__import__('hashlib').sha256((p/'tests/cases.py').read_bytes()+next(x for x in [p/'tests/expected.json',p/'tests/expected.json.gz'] if x.is_file()).read_bytes()).hexdigest();stamp=C/(n+'.sha')\n if o.exists() and stamp.is_file() and stamp.read_text()==sig:return read(o,[])").replace('j=json.loads(r.stdout);write(o,json.dumps(j));return j','j=json.loads(r.stdout);write(o,json.dumps(j));write(stamp,sig);return j');f.write_text(s)
PY
python3 -u manual_codefix.py raft > logs/raft-fix 2>&1