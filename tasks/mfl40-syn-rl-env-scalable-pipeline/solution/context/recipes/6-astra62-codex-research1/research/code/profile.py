"""Blindly transcribe specified input promises into a validator, then apply to actual fixture data."""
from pathlib import Path
import sys,time,json,traceback,concurrent.futures as F,subprocess,tempfile,shutil,random,os
from single import only_code
from api import ROOT as R
from live import digest,js,read,method
from pack import BASE
PROF=R/'profiles';PROF.mkdir(exist_ok=True)
PROMPT="""You are independently testing whether an engineering ticket describes the inputs its author really supplies. You see only the public issue, model, example and schema, not fixture construction or implementation. Return a single complete standard-library Python module implementing reject(data) -> None if data satisfies explicit PUBLIC INPUT promises, otherwise a short specific string naming the promise and observed violation. Check quantifiable claims actually made: field types, index domains, cross-references, bounds, uniqueness, order, graph topology, consistency conditions, value ranges and scale. Never invent preconditions: no reject for an unstated convention, absence of an optional field, output behavior, runtime promise, or intermediate quantities where a constraint is on final results. Limit to explicit guarantees you can verify cheaply from this input alone. Do not prove existence of answers, run the slow evaluator, check the submitter's output, generate examples or solve the underlying problem. Include the quoted/labeled promise in the error. Use readable code with early returns. Deterministic; must not mutate input. Full-scale workloads can contain 100k elements; keep validation linear or O(n log n), and never expand a compressed universe. You may import the public module model if it provides cheap validation helpers. Use no third-party packages, file I/O, networking or external commands."""
RUN="""import json,copy,os,sys
sys.path.insert(0,'/src')
import model,fixtures,guard
method=os.environ['METHOD']
def dump(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
bad=[]; total=0
for seed in (714392,19523,4171901):
 for large in ([False,True] if method in ('perf','indexlog','windowabi') and seed==714392 else [False]):
  iterable=fixtures.cases(seed,large=True) if large else fixtures.cases(seed)
  for i,d in enumerate(iterable):
   if method=='inverse':
    c,a=json.loads(dump(d));d={'context':c,'observation':model.encode(c,a)}
   elif method=='sql':
    from checklib import normdb
    d=normdb(open('/src/schema.sql').read(),d)
   d=json.loads(dump(d))
   total+=1
   try:msg=guard.reject(d)
   except Exception as e:msg='GUARD ERROR '+repr(e)[:180]
   if msg is not None and len(bad)<6:
    bad.append(dict(seed=seed,large=large,i=i,why=str(msg)[:350],preview=dump(d)[:430]))
print(json.dumps(dict(total=total,bad=bad)))
"""
N={'irsql':'data is one decoded JSON document from the requests table (the payload only), not the requests table or a batch.','irjq':'data is one JSON workload.','infer':'data is a JSON diagnostic input as described by the ticket.','opt':'data is one feasible JSON job object; do not validate a speculative plan.','inverse':'data is the CLI JSON object {context, observation}; do not check unobserved source constraints.','synth':'data is the JSON source, not the compiled artifact.','perf':'data is one JSON workload.','jq':'data is one JSON filter input value.','xslt':'data is one XML source document as a Python string. Use xml.etree.ElementTree if needed.','sql':'data is a dictionary table_name -> list of rows in schema column order; each row is a list; all tables present.','trigger':'data is an event stream as a list of rows in schema column order.'}
N.update(icupolicy='One decoded Unicode processing job. Public valid_job gives the domain; check additional explicit prose claims.',fontshape='One shaping run as a dictionary with glyphs and enabled. Public valid_job confirms the basic schema; verify the actual descriptive promises.',ldpolicy='one decoded native linking workload. The valid_job function in the public model is authoritative for input shape. Check other prose promises independently.',windowabi='An ordered sequence (list) of triples of SQLite integers. Validate actual domain restrictions on rows and traces in the public policy; no CLI wrapper.',indexlog='One database workload object with initial and stream, each event/query an array of positional values. Check the source input domain and interleaved state only as promised by the public issue.',proofscale='one actual JSON job object. model.valid_job(job) is public, use it. Check other explicit prose promises independently.',make='data is the decoded dictionary input-key to ordered list of Make words. Keys are presented without the CFG_ prefix.',sed='data is one ASCII document as a Python str, with terminating LF for each nonempty document, not a list of lines.',printps='data is a decoded JSON printer job dictionary. Check public input promises about the job, never inspect output marks.',flowxml=N['xslt'],flowsql=N['irsql'],flowjq=N['jq'],levels='data is one JSON request with job, queries and k. Apply the domain description to the inner job.',pareto='data is one JSON request with job and queries. Apply the domain description to the inner job.')
def profile(src,engine='q'):
    s=src.name;m=method(s);dg=digest(src);td=PROF/s;td.mkdir(exist_ok=True)
    pf=td/(dg+'.json');codefile=td/(dg+'.py')
    if pf.exists():return read(pf)
    ctx=(src/'instruction.md').read_text()+'\n\nInput to your reject function: '+N[m]+'\nPUBLIC MODEL:\n'+(src/'environment/work/model.py').read_text()
    ddl=src/'environment/work/schema.sql'
    if ddl.exists():ctx+='\nDDL:\n'+ddl.read_text()
    sample=next(iter((src/'environment/work').glob('example.*')),None)
    if sample:ctx+='\nFirst public example (may be abbreviated):\n'+sample.read_text()[:3200]
    for a in range(2):
        try:
            if codefile.exists():c=codefile.read_text()
            else:
                c=only_code(PROMPT,ctx,engine,False,5200,.16+.15*a);compile(c,'guard.py','exec')
                assert 'def reject(' in c;codefile.write_text(c)
            with tempfile.TemporaryDirectory(dir=R/'work') as tmp:
                w=Path(tmp)
                shutil.copy(src/'environment/work/model.py',w/'model.py');shutil.copy(src/'tests/fixtures.py',w/'fixtures.py')
                if ddl.exists():shutil.copy(ddl,w/'schema.sql')
                shutil.copy(R/'checklib.py',w/'checklib.py');(w/'guard.py').write_text(c);(w/'run.py').write_text(RUN)
                p=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1300m','--pids-limit=32','--tmpfs','/tmp:rw,size=32m','-e','METHOD='+m,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w)+':/src:ro',BASE,'python3','/src/run.py'],capture_output=True,timeout=55)
                if p.returncode:raise ValueError(p.stderr.decode(errors='replace')[-550:])
                res=json.loads(p.stdout);res.update(dg=dg,method=m);js(pf,res);print('PROFILE',s,res['total'],len(res['bad']),flush=True);return res
        except Exception as e:print('PROFERR',s,repr(e)[:190],flush=True)
    res={'dg':dg,'error':'failed to generate/run validator'};js(pf,res);return res
if __name__=='__main__':
    seen=set()
    with F.ThreadPoolExecutor(int(sys.argv[1])) as x:
        while True:
            for p in (R/'candidates').iterdir():
                if p.name in seen or not (R/'meta'/(p.name+'.json')).exists():continue
                seen.add(p.name);x.submit(profile,p,'q')
            time.sleep(2)
