import json,os,subprocess,sys
from pathlib import Path
from api import ROOT
from refine import serialized
from sharedhash import digest
n=sys.argv[1];d=ROOT/'handmade'/n
entry='''
if __name__ == "__main__":
    import json
    import sys
    with open(sys.argv[1], encoding="utf-8") as stream:
        print(json.dumps(analyze(json.load(stream)), allow_nan=False))
'''
test='''
def cases():
    import json
    for label, job, answer in jobs():
        step = {"args": ["run.json"], "out": "json"}
        if answer is not None:
            step["expect"] = answer
        yield {"name": label, "files": {"run.json": json.dumps(job)}, "steps": [step]}
'''
src={'TICKET':(d/'TICKET.md').read_text(),'BASELINE':'#!/usr/bin/env python3\n'+(d/'baseline.py').read_text()+entry,'PROGRAM':'#!/usr/bin/env python3\n'+(d/'fast.py').read_text()+entry,'SCENARIOS':(d/'jobs.py').read_text()+test}
q=ROOT/'queue'/n;i=ROOT/'ideas'/n
if q.exists() and q.read_text()!='perf_prompt':raise ValueError('name collision')
q.write_text('perf_prompt');i.write_text((d/'brief').read_text())
blob=d/'source.txt';blob.write_text(serialized(src))
subprocess.run([sys.executable,str(ROOT/'build_one.py'),'perf_prompt',n,str(blob),str(d/'packed'),str(d/'work')],check=True)
ver=ROOT/'revisions'/n;ver.mkdir(exist_ok=True)
if not(ROOT/'reviewed'/n).exists():
    (ver/'final.txt').write_text(blob.read_text())
    os.rename(d/'packed'/n,ROOT/'reviewed'/n)
(ROOT/'rawperf'/(n+'.txt')).write_text(blob.read_text())
print('passed public baseline comparison and stress',n)
