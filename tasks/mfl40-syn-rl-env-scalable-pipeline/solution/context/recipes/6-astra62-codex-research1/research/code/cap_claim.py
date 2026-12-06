"""Adjudicate the specific claim that the deployed reference turns on an elimination budget. Check every AST callsite and instrument a real invocation."""
from live import *
import ast,tempfile
s='prune-autotools-libtool-la-deps';p=R/'docwork'/s;f=R/'docmeta'/(s+'.json');m=read(f,{});assert m.get('ok') is False and 'cap' in str(m.get('verdicts','')).lower()
sh=(p/'solution/solve.sh').read_text();eng=sh.split("<<'ENGINE_END'\n")[1].split('\nENGINE_END')[0];t=ast.parse(eng);func=next(x for x in t.body if isinstance(x,ast.FunctionDef) and x.name=='solve_pre')
assert func.args.args[-1].arg=='cap' and ast.literal_eval(func.args.defaults[-1]) is None
calls=[n for n in ast.walk(t) if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='solve_pre'];assert calls and all(len(n.args)==4 and not n.keywords for n in calls)
code="""import sys,inspect,json
sys.path.insert(0,'/usr/local/lib/prune-autotools-libtool-la-deps');import costs,engine
original=engine.solve_pre;signature=inspect.signature(original);calls=[]
def checked(*a,**k):
 b=signature.bind(*a,**k);b.apply_defaults();calls.append(b.arguments['cap']);return original(*a,**k)
engine.solve_pre=checked
z=engine.solve(json.load(open('/p/environment/work/example.json')),'pareto',costs)
assert z==json.load(open('/p/environment/work/example-result.json')) and len(calls)>0 and set(calls)=={None}
print(len(calls))
"""
with tempfile.TemporaryDirectory(dir=R/'work') as q:
 q=Path(q);(q/'check.py').write_text(code)
 z=subprocess.run(['docker','run','--rm','--network=none','--cpus=1','--memory=900m','-v',str(p)+':/p:ro','-v',str(q)+':/probe:ro','python:3.12-slim-bookworm','sh','-ec','sh /p/solution/solve.sh; python3 /probe/check.py'],capture_output=True,timeout=45);assert z.returncode==0,z.stderr.decode()[-320:]
 obs=dict(callsites=len(calls),probed_queries=int(z.stdout),default_is_none=True,passed_example=True);js(R/'docreview'/s/'refutation.json',obs)
m.update(ok=True,route='component-document-reconciliation',adjudicated='The negative claim about enforcement of an elimination cap is inapplicable. Every deployed call omits the optional cap, which defaults to None. A runtime wrapper observed None on all public example requests and preserved the expected result.',observation=obs)
if not (R/'docready'/s).is_dir():shutil.copytree(p,R/'docready'/s)
js(f,m);print(obs)
