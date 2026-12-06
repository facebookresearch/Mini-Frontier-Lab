cat > /tmp/lab/prompts/domain <<'EOF'
You are authoring the *input definition* for a rigorously specified engineering task. A particular procedural synthetic test-data producer will not ship to the user. Replace it with a public input contract describing the actual data model and guarantees, so there is NO need to know private generating decisions. You get the private producer, reference algorithm, independent public correctness relation/semantics, the existing user-facing overview and a real example. All observable output choices remain defined by the supplied semantics, not by this description. Do not reproduce the generator, latent model, recovery algorithm, fixture seeds or particular outputs. Separate mathematically necessary input promises from incidental sampling patterns.
Output two exact sections:
=== OVERVIEW ===
A fresh, self-contained, concise technical overview and input domain for instruction.md. Include a task-specific title, context, useful definitions of input records/fields/types/units, size limits, dependencies between fields, actual structural promises on which the reference algorithm relies (including conditions that make an inverse job feasible/identifiable), degenerate cases and what a result represents. No runnable tools/paths/CLI (the exact interface will be appended); no hypothetical hidden rules. Do not claim all inputs/outputs are unique if any valid witness is accepted. Only assert bounds and promises you have checked against the code. Where appropriate specify a safe upper bound rather than the exact generator distribution. Output acceptance is still the public evaluator or predicate. Agent should not need the test data producer to solve. The public predicate described below is called in_domain(job). Do not claim it decides existential feasibility if that is only a promise.
=== CONTRACT ===
A public, readable Python 3.12 module domain.py defining in_domain(job) returning bool to check the documented *structural* well-formedness guarantees where practicable. It receives a parsed JSON value (for codec jobs it receives the original logical JSON object fed to the writer; for SQL it receives a dict of table names to arrays of rows; for fast/inv/opt/compile it receives the JSON source/job; for rpc it receives the full service instance). Independently check key fields, relevant types, size bounds, relationships/order/ranges or uniqueness assertions when claimed. Feasibility need NOT be re-solved; document nontrivial existential promises checked by construction. Use ordinary standard-library Python only; no oracle, no generator imports or guessed coefficients. It must accept EVERY job produced, including JSON roundtrip converting tuples to arrays and integer dict keys to strings. Do not add guessed restrictions that exclude valid jobs. Prefer readable truthful predicates over long artificial restrictions. No scripts or prints.
EOF
cat > /tmp/lab/domain.py <<'PY'
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,random,json,re,shutil,tempfile,subprocess,sys,hashlib
from api import chat
from pack import R,sections,dg,write,DOC,CLIENV
from sample import read
CAT={'sql':'reports','inv':'records','opt':'records','fast':'jobs','codec':'logical objects','rpc':'service instances','compile':'source artifacts'}
def make(p,st):
 base=p.name;f=st['fam'];nm=base+'-field';dest=R/'cand'/nm
 if dest.exists() or len(nm)>70:return
 wd=R/'work';rawstash=R/'fieldwork';rawstash.mkdir(exist_ok=True)
 try:
  pub=p/'environment/work';old=(p/'instruction.md').read_text()
  info=read(wd/(base+'.info'))
  code='\n'.join('=== '+k.name+' ===\n'+k.read_text() for k in sorted(pub.glob('*.py')))
  obs=(pub/'example.json').read_text()[:2000] if (pub/'example.json').exists() else '(binary only)'
  q='Family '+f+'\n'+old+'\n'+code+'\nReference:\n'+(p/'solution/solve.sh').read_text()+'\nExample preview:\n'+obs
  resp=rawstash/(nm+'.txt')
  if resp.exists():s=resp.read_text()
  else:
   s,reason,u,_=chat([dict(role='system',content=(R/'prompts/domain').read_text()),dict(role='user',content=q)],'d',9500,.28,True,budget=3400)
   resp.write_text(s)
  a=sections(s);assert len(a['OVERVIEW'])>180 and len(a['CONTRACT'])>120
  compile(a['CONTRACT'],'domain.py','exec')
  with tempfile.TemporaryDirectory(dir=R/'tmp',prefix='field-') as t:
   td=Path(t);d=td/'task';shutil.copytree(p,d)
   public=d/'environment/work';tests=d/'tests';(public/'profiles.py').unlink()
   for loc in (public,tests/'spec'):write(loc/'domain.py',a['CONTRACT'])
   repl="""The supported inputs follow the data model and promises above. The public predicate `in_domain(job)` in **/work/domain.py** checks the structural part of this contract; it is evaluated after JSON decoding. Inputs are well formed and the requested result exists."""
   if f in ('inv','opt','fast','codec','sql'):
    doc=DOC['inv' if f=='opt' else f]
    if f in ('inv','opt'):
     text=doc.split('The supported job profile')[0]+repl+' Any witness accepted by the supplied predicate is correct. A sample job and one valid answer are in /work/example.json and /work/example-result.json.'
    elif f=='fast':
     text=doc.split('The supported workload')[0]+repl+' The operational budget is 12 CPU seconds per input, including startup. The example in /work/example.json has result /work/example-result.json.'
    elif f=='sql':
     text=doc.split('The input profiles')[0]+repl+' Here job maps input table names to rows in declaration order. The SELECT has 60 CPU seconds per database. The example rows and their report are in /work/example.json and /work/example-result.json.'
    else:
     text=doc.split('The input profile')[0]+repl+' Here the structural predicate applies to the logical object encoded by the writer. Each input is a complete stream from that writer. A sample stream and one decoded object are /work/example.bin and /work/example-result.json.'
    if f!='sql':text+=CLIENV%('12' if f=='fast' else '60')
    text=text.replace('semantics and input profiles','semantics and domain definition')
    if f=='opt':text=text.replace('Python 3.12 and its standard library are installed.', 'Python 3.12 includes numpy==2.2.6, scipy==1.14.1, sympy==1.14.0, mpmath==1.3.0 and z3-solver==5.3.2.0.')
   elif f=='rpc':
    text=(R/'prompts/rpc-doc').read_text()
    text=re.sub(r'The authoritative dataset profile.*?read back as JSON\.',repl+' Here job means the full instance on the service side.',text,flags=re.S)
   else:
    text=(R/'prompts/compile-doc').read_text()
    text=re.sub(r'Supported source artifacts are.*?scales 1 through 4\.',repl,text,flags=re.S)
   assert 'profiles.py' not in text
   write(d/'instruction.md',a['OVERVIEW'].strip()+'\n\n'+text.strip()+'\n')
   vf=tests/'verify.py';v=vf.read_text()
   if f in ('rpc','compile'):
    v=v.replace("job=wire(profiles.make(seed,scale))","job=wire(profiles.make(seed,scale))\n    from domain import in_domain\n    if not in_domain(job):raise ValueError('instance outside public domain')")
   else:
    v=v.replace('job = json_form(profiles.make(seed, scale))',"job = json_form(profiles.make(seed, scale))\n    from domain import in_domain\n    if not in_domain(job):raise ValueError('instance outside public domain')")
   assert 'from domain import in_domain' in v
   write(vf,v)
   # Replay well-formedness on all frozen seeds and 27 additional seeds (including the extremes).
   tm=td/'fieldcheck.py';write(tm,"""import sys,json,random
sys.path[:0]=['/testing/spec','/testing']
import profiles,verify,domain
rng=random.Random(5931074)
cases=list(zip(verify.SEEDS,verify.STAGES))+[(0,1),(1,4),(2**63-1,3)]+[(rng.randrange(1<<63),i%4+1) for i in range(24)]
for seed,scale in cases:
 job=json.loads(json.dumps(profiles.make(seed,scale),sort_keys=True,allow_nan=False))
 if not domain.in_domain(job):raise ValueError(f'public contract rejects seed={seed} scale={scale}')
print(len(cases))
""")
   img='lab-math' if f=='opt' else 'python:3.12-slim-bookworm'
   r=subprocess.run(['docker','run','--rm','--read-only','--tmpfs','/tmp','--network','none','--cpus','1','--memory','2g','-e','OPENBLAS_NUM_THREADS=1','-e','PYTHONDONTWRITEBYTECODE=1','-v',f'{tests}:/testing:ro','-v',f'{tm}:/check.py:ro',img,'python3','/check.py'],capture_output=True,timeout=65)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-800:])
   os.rename(d,dest);h=dg(dest)
   write(wd/(nm+'.info'),json.dumps({**info,'fam':'field-'+f,'slug':nm,'core':base,'parent':st['hash']}));write(R/'stats'/(nm+'.json'),json.dumps(dict(hash=h,fam='field-'+f,core=base,parent=st['hash'],distinct=st['distinct'])))
   write(R/'probe'/(nm+'.json'),json.dumps(dict(ok=True,hash=h,kind='input-contract-replay',n=int(r.stdout),parent=st['hash'])))
   print(time.strftime('%H:%M:%S'),'field ready',nm,flush=True)
 except Exception as e:
  (rawstash/(nm+'.err')).write_text(str(e)[-1400:]);print('field fail',nm,str(e)[-140:],flush=True)
def main():
 seen=set();pending={};rng=random.Random(129)
 with ThreadPoolExecutor(32) as ex:
  while not (R/'FIELD_STOP').exists():
   pending={k:v for k,v in pending.items() if not v.done()};opts=[]
   for a in (R/'stats').glob('*.json'):
    st=read(a);f=st.get('fam');nm=a.stem
    if f not in CAT or nm in seen or (R/'cand'/(nm+'-field')).exists():continue
    if f=='codec' and int(st['hash'][:2],16)>38:continue
    if f=='fast' and read(R/'probe'/a.name).get('wrapper_likely'):continue
    if read(R/'probe'/a.name).get('ok')==False:continue
    opts.append((rng.random()+(1.0 if f in ('inv','opt','rpc','compile') else 0),nm,st))
   opts.sort(reverse=True)
   for _,nm,st in opts[:max(0,32-len(pending))]:seen.add(nm);pending[nm]=ex.submit(make,R/'cand'/nm,st)
   time.sleep(3)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u domain.py > logs/field 2>&1