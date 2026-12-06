from concurrent.futures import ThreadPoolExecutor
import json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from api import chat,ROOT
from sections import parse
from refine import serialized
D=ROOT/'scale-work';D.mkdir(exist_ok=True)
SYS="""Design the original engineering performance repair described in the technical brief for a production Linux job. Produce four strictly named plain sections: === TICKET ===, === BASELINE ===, === PROGRAM === and === END ===. The brief identifies a distinct core algorithm. Select a coherent concretely bounded input/output profile tailored to it, originally motivated by the application data. Do not overpromise unsupported features. TICKET.md must ask for /usr/local/bin/NAME JOB.json producing one JSON value, exit 0, from valid UTF-8 JSON data. Name all fields, order, types, units, ties, bounds and overflow policy; give a clear technical description. State that /work/baseline.py is the precise normative slow implementation and include that the big workloads must finish within 25 seconds per invocation on 2 CPU/2 GiB. Prefer meaningful domain outputs to reporting generic arbitrary digests. No unrelated flags.\nBoth BASELINE and PROGRAM are complete standard-library Python 3.12 modules defining analyze(job), with NO CLI or top-level execution. A standardized CLI launcher will call that function. In BOTH, neither mutate shared state across calls nor use hidden seeds, expected values, names or fixture shortcuts. The baseline is an honest simple accurate non-optimized algorithm, useful as a specification on small data. The program gives the correct general asymptotically better algorithm. Construct a real 100x asymptotic gap on valid inputs, so typical optimized code remains comfortably inside the budget on stress families. Ensure all reasonable corner cases align. No external libraries. Keep scope and code small enough to complete, but genuinely difficult. Choose exact integers, rational pairs, or modular counts where appropriate. No code fences. A separate person will generate workloads. No public benchmark-specific examples."""
CASES="""You are creating independent valid workloads for a performance repair. The public ticket and honest executable small-input oracle below are complete; proposed fast code is deliberately unavailable. Produce a single === SCENARIOS === section with a Python stdlib function jobs() yielding triples (unique_label, job_dict, optional_known_json_result). Use None for no separately derived oracle. Never call a candidate or reference, read fixtures, or hard-code broad output arrays. Exactly match the actual baseline's recognized keys and the stated valid input domain. Provide 12–20 varied SMALL cases first, including empty/boundary (only when valid), exact ties, degeneracy, multi-feature interactions and fixed-seed randomly generated nontrivial cases; independently derive an expected answer if simple and certain. After those, yield at least two LARGE deterministically constructed workloads of different shapes stressing the *observable requested* 25s scaling requirement. The honest baseline must perform at least hundreds of millions of real inner operations on the principal large case, and the optimized algorithm must be comfortably fast. Stay inside all publicly documented numeric and size bounds. Keep the serialized outputs under about 700KB (few queries or aggregate reporting where appropriate); do not make outputs themselves the bottleneck. Prefer a large case with independently obvious boundary results when possible. Preserve problem diversity and avoid making every dataset satisfy a simplifying invariant. The first small case is a public worked example. Return only actual function source and needed imports under the section marker."""
WRAP="""

if __name__ == "__main__":
    import json
    import sys
    with open(sys.argv[1], encoding="utf-8") as stream:
        result = analyze(json.load(stream))
    print(json.dumps(result, allow_nan=False, separators=(",", ":")))
"""
DRIVE="""

def cases():
    import json
    for label, data, known in jobs():
        step = {"args":["job.json"], "out":"json"}
        if known is not None:
            step["expect"] = known
        yield {"name":label, "files":{"job.json":json.dumps(data,allow_nan=False)}, "steps":[step]}
"""
def generate(line):
    name,brief=line.split('|',1);d=D/name;d.mkdir(exist_ok=True)
    for group,value in (('ideas',brief),('queue','perf_prompt')):
        p=ROOT/group/name
        if p.exists() and p.read_text()!=value:raise ValueError('name collision '+name)
        p.write_text(value)
    raw=ROOT/'rawperf'/(name+'.txt')
    if raw.exists():return
    try:
        for i in range(3):
            src=d/'author.txt'
            if src.is_file():break
            txt,why,u=chat([dict(role='system',content=SYS.replace('/NAME ',f'/{name} ')),dict(role='user',content=f'{name}\n{brief}')],'d',16400,.5,True,budget=3700)
            (d/f'draft-{i}').write_text(txt);s=parse(txt)
            if why!='stop' or not {'PROGRAM','BASELINE','TICKET'}<=s.keys():continue
            try:
                for k in ('BASELINE','PROGRAM'):
                    if 'def analyze(' not in s[k]:raise ValueError(k)
                    compile(s[k],k,'exec')
                    s[k]='#!/usr/bin/env python3\n'+s[k].removeprefix('#!/usr/bin/env python3\n').rstrip()+WRAP
            except (ValueError,SyntaxError):continue
            src.write_text(serialized(s))
        sections=parse(src.read_text());msg=sections['TICKET']+'\n\n/work/baseline.py:\n'+sections['BASELINE']
        for i in range(3):
            t,why,u=chat([dict(role='system',content=CASES),dict(role='user',content=msg)],'d',13500,.42,True,budget=2400)
            (d/f'input-{i}').write_text(t);pieces=parse(t);code=pieces.get('SCENARIOS','')
            if why!='stop' or 'def jobs(' not in code:continue
            try:compile(code,'jobs','exec')
            except SyntaxError:continue
            sections['SCENARIOS']=code+DRIVE
            tmp=raw.with_suffix('.scale-new');tmp.write_text(serialized(sections));tmp.replace(raw);break
        if not raw.is_file():raise ValueError('incomplete workload module')
        result=subprocess.run([sys.executable,str(ROOT/'build_one.py'),'perf_prompt',name,str(raw),str(d/'packed'),str(d/'work')],capture_output=True,timeout=470)
        if result.returncode:
            err=(result.stdout+result.stderr).decode(errors='replace')[-4000:];(d/'capture.error').write_text(err)
            g=ROOT/'progress'/(name+'.error')
            if not g.exists():g.write_text(err)
            print(time.strftime('%H:%M:%S'),'check needed',name,flush=True)
        else:
            dest=ROOT/'candidates'/name
            if not dest.exists():os.rename(d/'packed'/name,dest)
            print(time.strftime('%H:%M:%S'),'two-implementation capture',name,flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1400:])
with ThreadPoolExecutor(max_workers=26) as pool:list(pool.map(generate,(ROOT/'scale-briefs').read_text().splitlines()))
