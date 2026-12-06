"""Packager for method B (optimisation tasks checked by a public scorer).  python3 package_plan.py --watch"""
import argparse, concurrent.futures as F, json, os, shutil, subprocess, time, traceback
from pathlib import Path
from package import ROOT, OUTPUT, TOML, TESTSH, write, solve_sh
from sections import parse
NOTE=('> **Pass condition.** A printed plan passes when the public validator `/work/contract.py` accepts it and its score is not worse than the '
      'per-instance `target` described under "Acceptance" at the end of this document. Wherever the text below says "optimal", "minimum" or '
      '"must achieve", read it as the goal the planner aims for; the check that is applied is the one under "Acceptance".\n')
def with_note(ticket):
    if NOTE.split(".")[0] in ticket: return ticket
    head,_,rest=ticket.partition("\n")
    if head.startswith("# ") and rest.strip(): return head+"\n\n"+NOTE+"\n"+rest.lstrip("\n")
    return NOTE+"\n"+ticket
FOOT='''

## Acceptance

The planner is run black-box as an unprivileged user (so the installed file must be readable and executable by every user): for each instance a fresh directory holding only `instance.json` is created and `/usr/local/bin/{slug} <absolute path of instance.json>` is run there. Each run must finish within 60 seconds with exit status 0 and print a single JSON value on standard output (standard error is ignored).

In addition to the fields described above, every instance file carries one more top-level key, `target`: either a JSON array of integers or `null`. Wherever this document asks for a minimum-score (optimal) plan, the check that is actually applied is the following one. When `target` is an array, it is the score of a known feasible plan for that instance (not necessarily the minimum possible score), and the printed plan is accepted when `score(instance, plan)` from `/work/contract.py` accepts it and returns a score that is lexicographically less than or equal to `target` (scores are compared as lists of integers; a plan with a larger score is rejected, and so is `null`). A plan with the minimum possible score therefore always passes, and there is no tie-break between plans of equal score. When `target` is `null`, the instance has no feasible plan and the output must be `null`. `score` ignores the `target` key.

`/work/example.json` is a worked instance (including its `target`) and `/work/example-plan.json` is one accepted plan for it (score `{cost}`). Python 3.12 (standard library only) is available in the image.
'''
def build(slug,overwrite=False,rawdir='rawplan'):
    final=OUTPUT/slug
    if final.is_dir() and not overwrite:return
    parts=parse((ROOT/rawdir/(slug+'.txt')).read_text(),first='CONTRACT')
    if missing:={'TICKET','PROGRAM','CONTRACT','SCENARIOS'}-set(parts):raise ValueError(f"Missing sections {missing}")
    w=ROOT/'work'/slug
    if w.exists():shutil.rmtree(w)
    tests=w/'tests';sol=w/'solution';env=w/'environment'
    src=parts['PROGRAM']
    if not src.startswith('#!'):src='#!/usr/bin/env python3\n'+src
    compile(src,'planner','exec');compile(parts['CONTRACT'],'contract.py','exec');compile(parts['SCENARIOS'],'cases.py','exec')
    if 'def score' not in parts['CONTRACT'] or 'def instances' not in parts['SCENARIOS']: raise ValueError("score()/instances() missing")
    ticket=parts['TICKET'].rstrip().replace('/usr/local/bin/SLUG','/usr/local/bin/'+slug)
    if len(ticket)<1500: raise ValueError("ticket too short")
    if '/usr/local/bin/'+slug not in ticket:ticket=f'Install the planner at `/usr/local/bin/{slug}`.\n\n'+ticket
    if '/work/contract.py' not in ticket: raise ValueError("ticket does not name /work/contract.py")
    tests.mkdir(parents=True,mode=0o755)
    write(tests/'contract.py',parts['CONTRACT']);write(env/'work/contract.py',parts['CONTRACT'])
    write(tests/'cases.py',parts['SCENARIOS']);write(tests/'verify.py',(ROOT/'plan_driver.tpl').read_text().replace('__COMMAND__',slug))
    progfile=ROOT/'work'/(slug+'.prog'); write(progfile,src,0o755)
    write(sol/'solve.sh',solve_sh(slug,src),0o755)
    cmd=['docker','run','--rm','--network=none','--read-only','--memory=2g','--cpus=2','--pids-limit=180','--tmpfs','/tmp:rw,exec,mode=1777,size=500m',
         '-v',f'{tests}:/tests:ro','-v',f'{progfile}:/usr/local/bin/{slug}:ro','-v',f'{ROOT}/plan_capture.py:/capture.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','/capture.py']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=500)
    if p.returncode:raise RuntimeError(p.stderr.decode(errors='replace')[-4000:] or f"capture exit {p.returncode}")
    found=json.loads(p.stdout);demo=found['demo']
    write(tests/'objectives.json',json.dumps(found['objectives'],indent=1)+'\n')
    write(env/'work/example.json',json.dumps(demo['instance'],indent=2)+'\n')
    write(env/'work/example-plan.json',json.dumps(demo['plan'],indent=2)+'\n')
    write(tests/'test.sh',TESTSH.replace('# Runs the black-box fixture cases in /tests/cases.py against the installed command and compares every\n# observable result with /tests/expected.json (captured from the reference implementation).','# Runs the installed planner on every instance of /tests/cases.py, validates each plan with the public contract\n# (/tests/contract.py, identical to /work/contract.py) and requires a score not worse than the target of the instance in /tests/objectives.json.'),0o755)
    write(env/'Dockerfile','FROM python:3.12-slim-bookworm\nWORKDIR /work\nCOPY work/ /work/\n')
    write(w/'instruction.md',with_note(ticket)+FOOT.replace('{slug}',slug).replace('{cost}',json.dumps(demo['cost'])))
    write(w/'task.toml',TOML.replace('software-engineering','optimization'))
    write(ROOT/'meta'/(slug+'.json'),json.dumps(dict(slug=slug,extra='plan',method='plan',ncases=sum(1 for c in found['objectives'] if c!='skip'),notes=found.get('notes'),time=time.time())))
    files=[p for p in w.rglob('*') if p.is_file()]
    if len(files)>150 or sum(p.stat().st_size for p in files)>4500000:raise ValueError("Over task limits")
    if final.exists(): shutil.rmtree(final)
    shutil.copytree(w,OUTPUT/('.'+slug+'-packing'));os.rename(OUTPUT/('.'+slug+'-packing'),final)
def go(slug,overwrite=False):
    try:
        build(slug,overwrite);(ROOT/'progress'/(slug+'.error')).unlink(missing_ok=True)
        print(time.strftime('%H:%M:%S'),'OK',slug,flush=True)
    except Exception as exc:
        (ROOT/'progress'/(slug+'.error')).write_text(traceback.format_exc()[-5000:])
        print(time.strftime('%H:%M:%S'),'ERR',slug,str(exc)[-200:].replace('\n',' '),flush=True)
if __name__=='__main__':
    P=argparse.ArgumentParser();P.add_argument("--watch",action="store_true");P.add_argument("-j",type=int,default=12);a=P.parse_args()
    seen={}
    with F.ThreadPoolExecutor(max_workers=a.j) as pool:
        while True:
            jobs=[]
            for p in sorted((ROOT/'rawplan').glob('*.txt')):
                if (OUTPUT/p.stem).exists() or seen.get(p)==p.stat().st_mtime_ns:continue
                seen[p]=p.stat().st_mtime_ns;jobs.append(pool.submit(go,p.stem))
            for f in F.as_completed(jobs):f.result()
            if not a.watch:break
            time.sleep(3)
