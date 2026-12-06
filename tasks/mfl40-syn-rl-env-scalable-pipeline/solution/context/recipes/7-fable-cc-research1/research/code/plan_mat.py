"""Store the graded instances of plan tasks as data.  python3 plan_mat.py [--watch] [--dry] [slug ...]
The generator module tests/cases.py written by the drafting model carries working-out comments and "opt"/"witness" fields that
can disagree with the stored targets (the reference's real scores).  This replaces it by tests/instances.json (name + input of
every graded instance, in order) and a loader, drops the "skip" entries of objectives.json, and keeps a backup in history/."""
import argparse, json, shutil, subprocess, sys, time, glob
from pathlib import Path
import state
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'
DUMP='''
import sys, json, random
sys.path.insert(0, "/tests")
from cases import instances
random.seed(938471)
out = []
for i, it in enumerate(instances()):
    out.append({"name": str(it.get("name", i)), "input": it["input"]})
sys.stdout.write(json.dumps(out, sort_keys=False))
'''
LOADER='''"""Graded instances, stored as data in instances.json (same directory).

instances() returns them in grading order as {"name": ..., "input": ...}; "input" is the instance exactly as the planner
receives it, except for the key "target", which the verifier adds from the entry with the same index in objectives.json.
"""
import json
from pathlib import Path


def instances():
    return json.loads((Path(__file__).resolve().parent / "instances.json").read_text())
'''
def dump(tests):
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=2g','--cpus=1','--pids-limit=100','--tmpfs','/tmp:rw,size=200m',
         '-v',f'{tests}:/tests:ro','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-c',DUMP]
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=300)
    if p.returncode: raise RuntimeError(p.stderr.decode(errors='replace')[-500:])
    return json.loads(p.stdout)
def log(*a):
    line=time.strftime('%H:%M:%S',time.gmtime())+' '+' '.join(str(x) for x in a); print(line,flush=True)
    with open(ROOT/'logs/plan_mat.log','a') as f: f.write(line+'\n')
def one(slug,dry=False):
    d=CAND/slug; tests=d/'tests'
    if not (tests/'objectives.json').exists() or (tests/'instances.json').exists(): return None
    old_t=state.tdg(d)
    a=dump(tests); b=dump(tests)
    if a!=b: return 'nondeterministic'
    obj=json.loads((tests/'objectives.json').read_text())
    if len(obj)!=len(a): return f'length {len(obj)} vs {len(a)}'
    keep=[i for i,o in enumerate(obj) if o!='skip']
    if not keep: return 'no graded instance'
    inst=[a[i] for i in keep]; tg=[obj[i] for i in keep]
    for it in inst:
        if not isinstance(it['input'],dict) or 'target' in it['input']: return 'bad instance shape'
    body=json.dumps(inst,indent=1)
    if len(body)>1500000: body=json.dumps(inst,separators=(',',':'))
    if len(body)>3000000: return 'too large'
    if dry: return f'dry ok {len(inst)} instances {len(body)} bytes'
    bak=ROOT/'history'/f'{slug}.tests_pre_planmat'
    if not bak.exists(): shutil.copytree(tests,bak)
    (tests/'instances.json').write_text(body+'\n'); (tests/'instances.json').chmod(0o644)
    (tests/'cases.py').write_text(LOADER)
    (tests/'objectives.json').write_text(json.dumps(tg,indent=1)+'\n')
    new_t=state.tdg(d)
    # blind results stay valid: same instances, same targets, same order
    for f in glob.glob(str(ROOT/'cov'/f'{slug}.*.json')):
        j=state.jload(f)
        if j and j.get('tdg')==old_t:
            j['tdg']=new_t; Path(f).write_text(json.dumps(j))
    return f'ok {len(inst)} instances {len(body)} bytes (dropped {len(obj)-len(keep)} skip)'
if __name__=="__main__":
    P=argparse.ArgumentParser(); P.add_argument('slugs',nargs='*'); P.add_argument('--watch',action='store_true'); P.add_argument('--dry',action='store_true'); P.add_argument('--until',type=int,default=0)
    a=P.parse_args()
    while True:
        todo=a.slugs or [d.name for d in sorted(CAND.iterdir()) if (d/'tests'/'objectives.json').exists() and not (d/'tests'/'instances.json').exists()]
        for s in todo:
            if (ROOT/'progress'/f'{s}.planmat_skip').exists() and not a.slugs: continue
            try: r=one(s,a.dry)
            except Exception as e: r='error '+repr(e)[:300]
            if r is None: continue
            log(s,r)
            if not r.startswith('ok') and not a.dry: (ROOT/'progress'/f'{s}.planmat_skip').write_text(r)
        if not a.watch or (a.until and time.time()>a.until): break
        time.sleep(20)
