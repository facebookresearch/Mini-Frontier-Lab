"""Expose a per-assignment component ledger, check recomposition on actual plans, then repair domain text against that evidence."""
from live import *
from audit import footer
from rawquality import chunks,PROMPT
from structured import call
from lintpublic import flags
from artifactmap import extrarole,issues
import ast,copy,concurrent.futures as F,tempfile
for d in ('cardwork','cardmeta','cardready','cardpool','card-admit','cardreview'):(R/d).mkdir(exist_ok=True)
def ledger(src):
    t=ast.parse(src);fn=next(n for n in t.body if isinstance(n,ast.FunctionDef) and n.name=='score');fn=copy.deepcopy(fn);fn.name='components'
    class Z(ast.NodeTransformer):
        def visit_FunctionDef(self,n):return self.generic_visit(n) if n is fn else n
        def visit_Assign(self,n):
            if any(isinstance(a,ast.Name) and a.id=='_term_cost' for a in n.targets):
                assert isinstance(n.value,ast.Call) and n.value.func.id=='contribution';return [n,ast.copy_location(ast.Expr(ast.Call(ast.Attribute(ast.Name('_rows',ast.Load()),'append',ast.Load()),[ast.List([copy.deepcopy(n.value.args[1]),ast.Name('_term_cost',ast.Load())],ast.Load())],[])),n)]
            return self.generic_visit(n)
        def visit_Return(self,n):return ast.copy_location(ast.Return(ast.Name('_rows',ast.Load())),n)
    y=Z().visit(fn);y.body=[ast.parse('_rows=[]').body[0]]+[z for z in y.body if not isinstance(z,ast.Expr) or not isinstance(z.value,ast.Constant)];ast.fix_missing_locations(y)
    out=ast.unparse(y);assert '_rows.append' in out
    return '"""Inspect one complete valid-domain decision vector. A None entry ends the ledger at the first disallowed component."""\nfrom model import *\n'+''.join('from model import '+v.name+'\n' for v in t.body if isinstance(v,ast.FunctionDef) and v.name.startswith('_'))+'\n'+out+'\n'
VERIFY="""import model,fixtures,components,random,itertools,json,sys
rng=random.Random(7571);states=0;neg=0;illegal=0;tags=set()
for seed in (714392,48521):
 for req in fixtures.cases(seed):
  job=req['job'];d=list(model.domains(job))
  plans=([tuple(rng.choice(tuple(a)) for a in d) for _ in range(9)] if d else [()])
  for v in plans:
   cs=components.components(job,v);tags.update(t for t,x in cs)
   x=None if any(a is None for _,a in cs) else [sum(a[i] for _,a in cs) for i in range(2)]
   g=model.score(job,v);assert g==x;states+=1;neg+=int(g is not None and min(g)<0);illegal+=int(g is None)
assert states>30
print(json.dumps(dict(assignments=states,negative=neg,illegal=illegal,tags=sorted(tags))))
"""
def one(s):
    old=R/'fproofwork'/s;e=read(R/'fproofmeta'/(s+'.json'),{});rv=R/'cardreview'/s;rv.mkdir(exist_ok=True);m=method(s);w=R/'cardwork'/s
    try:
        if not w.exists():shutil.copytree(old,w)
        pub=w/'environment/work';te=w/'tests';body=ledger((pub/'model.py').read_text());(pub/'components.py').write_text(body);(te/'components.py').write_text(body);(te/'component_check.py').write_text(VERIFY)
        z=subprocess.run(['docker','run','--rm','--network=none','--read-only','--cpus=1','--memory=1100m','--pids-limit=35','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(te)+':/src:ro','python:3.12-slim-bookworm','python3','/src/component_check.py'],capture_output=True,timeout=90)
        if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-370:])
        checks=json.loads(z.stdout);js(rv/'measure.json',checks);ft=footer(m,s)
        q='''Write a short accurate domain description for a real bounded optimization task. Use only domain facts verified by the provided public code. Explain the job shape and identifiers, what each decision means and in what order, and the components of its two costs/legality in 2–4 concise paragraphs. The exact score and total vector are explicitly delegated to /work/model.py. In particular do not claim costs are nonnegative unless guaranteed. Do not falsely claim global optimality conditions, graph closures, units, non-existent helper files/functions or full external-standard conformance. Compare any criticism of the previous ticket to the code: correct real factual errors, independent of the original author. Do not retell the generic executable/pinning/top-k protocol which is appended automatically. Do not reveal an optimization algorithm or require the developer to create test artifacts. Return 'issue' only, with no role instructions or comments to the author.'''
        brief=(R/'ideas'/s).read_text().split('|',1)[-1];msg='Project '+s+'; brief: '+brief+'\nPublic code:\n'+(pub/'model.py').read_text()+'\nAn actual example job:\n'+(pub/'example.json').read_text()[:3800]+'\nPrior (fallible) negative review, for cross-checking:\n'+json.dumps(e.get('verdicts',[]))[:2900]+'\nMeasurements from score vs ledger: '+json.dumps(checks)[:900]
        v=read(rv/'ticket.json')
        if not v:v,_=call([dict(role='system',content=q),dict(role='user',content=msg)],['issue'],limit=2050,budget=0,temp=.14,engine='q');js(rv/'ticket.json',v)
        dom=v['issue'].strip();assert len(dom)>115 and not flags(dom) and not extrarole(dom)
        note='For inspecting any complete in-domain assignment, components(job, plan) in /work/components.py lists its tagged cost pairs in evaluation order. Add both coordinates independently. A None entry marks the first illegal component and makes the plan illegal. Costs and multiplicities are exact integers. This inspection helper is already provided.'
        pins="Pin indices refer to the decision order from domains(job). Repeating the same pin has no further effect. Conflicting values at the same index, or a value outside that decision's domain, permit no complete assignment."
        (w/'instruction.md').write_text(dom+'\n\n'+note+'\n\n'+ft+'\n\n'+pins+'\n');assert not issues(w,m,ft)
        vs=[]
        for part in chunks(w):
            ver,_=call([dict(role='system',content=PROMPT+' First identify a real promise in this exact cost definition. Do not require the public policy to implement the solver, and distinguish private staging paths in the shell installer from the final executable. Express a specific conflict if you reject.'),dict(role='user',content=part)],['observation','status'],limit=1200,budget=0,temp=.08,engine='q');vs.append(ver)
        ok=all(x['status'].strip().upper()=='PASS' for x in vs);dg=digest(w)
        if ok and not (R/'cardready'/s).exists():shutil.copytree(w,R/'cardready'/s)
        js(R/'cardmeta'/(s+'.json'),dict(s=s,method=m,orig=e['orig'],ok=ok,dg=dg,measure=checks,prior=e.get('verdicts',[]),reviews=vs,route='per-assignment-components'));print('CARD',s,ok,checks['assignments'],flush=True)
    except Exception as ex:js(R/'cardmeta'/(s+'.json'),dict(s=s,method=m,ok=False,error=str(ex)[:640]));print('CARDERR',s,str(ex)[:150],flush=True)
if __name__=='__main__':
    todo=[p.stem for p in (R/'fproofmeta').glob('*.json') if not (z:=read(p,{})).get('ok') and z.get('assignments')]
    priority=['phi-move-parallel-copy-scheduling','xdr-record-marking-fragment-stream','prune-autotools-libtool-la-deps']
    with F.ThreadPoolExecutor(17) as ex:list(ex.map(one,sorted(todo,key=lambda s:(s not in priority,s))))
