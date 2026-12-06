from concurrent.futures import ThreadPoolExecutor
import json, os, shutil, subprocess, sys, time, traceback
from pathlib import Path
from api import ROOT, chat
from sections import parse
from refine import serialized
from base import ensure
STORE=ROOT/'witness-work'
STORE.mkdir(exist_ok=True)
FOUNDATION="""You author original Linux engineering jobs that use a constructive certificate. Design the precise observable capability in the supplied brief. Narrow to a coherent mathematically correct, practicable and nontrivial profile if the request is overbroad. It must still require genuine computational work. Avoid implementation mandates, private testing details and ambiguous numerical policies. Use supplied libraries only. Model all external data locally. No biological, armed, offensive security or benchmark-specific content.
Return three complete plain sections, each headed by its own exact marker:
=== TICKET ===
Write a concise engineering ticket for a user who has the existing public Python semantic checker data_contract.py in /work and needs a NEW working /work/recover.py. The command is python3 /work/recover.py INPUT.json, successful exit 0 and stdout a single JSON value. Once the checkout is copied, python3 PATH/TO/recover.py INPUT.json also works, including from unrelated working directories. Specify input and output schemas, domain, dimensions, bounds, units, identity and gauge conventions, required proof properties, any tolerances and precisely what counts as a correct response. All valid inputs are known to admit at least one solution, so no infeasible handling. /work/data_contract.py function validate(job, result) is the normative acceptance definition; mention it explicitly. Multiple valid solutions should be accepted where intrinsic. No invented arbitrary formatting, no unsupported side requirements, no samples (an actually checked public sample is added later). Use a realistic engineering objective and natural terms. Avoid artificial search puzzles.
=== CONTRACT ===
A complete Python 3 module with validate(job, result) -> literal True when the proposal satisfies the entire declared contract, else False OR raises an exception. It may use the pinned installed packages. Directly and independently test all semantic properties on the FULL job + proposal, by reconstructing observations, checking a witness/identity, verifying bounds/dimensions, representation, completeness and any required minimality. Do not find an acceptable output for the caller or contain a full solver. The thing the trainee must produce must never be trivial to obtain by copying this module. For floats, reject nonfinite values, unbounded/gauge-scaling tricks, with legitimate tolerances. For exact witnesses check dimensions, genuine JSON integer types if necessary, positivity, etc; avoid arbitrary restrictions or fixed numbering of equivalent outputs. Do not import trainee code, read files, use the test generator, or mutate global state.
=== SCENARIOS ===
Independent Python code defining jobs() yielding tuples (label, job, planted_valid_answer), all JSON serializable, no numpy scalar output, with at least TEN distinct capable examples and a planted valid answer for EACH. Use original natural problem structure to manufacture valid labeled observation datasets FROM known configurations with an independent forward calculation or a provable exact construction; never solve via recover.py, never import the proposed solver, and avoid a reimplementation of the search. Ensure every planted answer exactly meets your output spec. At least five independently varied random seeded or systematic cases with different observations, including hard nonlocal and degenerate cases relevant to your ticket. Cover all promised features explicitly and use enough dimensions that constant answers or fixture-specific hacks fail. Include a tiny public example first. Keep verification fast, seeds private, no hints or planted solutions in input data, no relying on JSON key order. Use at most a few seconds per job. Return no text after === END ===."""
IMPLEMENT="""Implement an original engineering tool from its public user ticket and normative validator below. Output ONLY a full Python module under === PROGRAM === followed by === END ===. Define recover(job) returning a general correct JSON-compatible result. The wrapper will supply the JSON command-line interface (NO __main__). Solve arbitrary valid instances by the engineering algorithm, not matching examples, planted generation conventions, or introspecting validation code. Numerical inputs may have any supported orientation/gauge; avoid relying on a particular random family. Use a public checker as an optional sanity check only. Include adequate diagnostics internally and make computation explicit and readable. All external libraries are limited to the supplied pinned profile. One coherent production-quality solution. Do not produce test cases. No unbounded brute force on the declared valid dimensions."""
DRIVER="""
def observations(project):
    import json
    from support import run
    from independent_checker import validate

    signatures = set()
    for index, (label, job, known) in enumerate(jobs()):
        encoded = json.dumps(job, allow_nan=False, sort_keys=True)
        input_path = project / ("calibration %02d.json" % index)
        input_path.write_text(encoded, encoding="utf-8")
        if validate(job, known) is not True:
            raise ValueError("Manufactured observation has no valid construction: " + label)
        process = run(["python3", str(project / "recover.py"), str(input_path)], cwd=project.parent, timeout=55)
        result = json.loads(process.stdout)
        if validate(job, result) is not True:
            raise ValueError("Certificate was rejected for " + label)
        signatures.add(encoded)
        yield label, {"verified_input": label}
    if len(signatures) < 10:
        raise ValueError("Expected at least ten different observation sets")
"""
CLI="""
if __name__ == "__main__":
    import json
    import sys
    with open(sys.argv[1], encoding="utf-8") as stream:
        computed = recover(json.load(stream))
    print(json.dumps(computed, allow_nan=False))
"""
def mainrow(line):
    name,profile,brief=line.split('|',2)
    d=STORE/name;d.mkdir(exist_ok=True)
    try:
        for k,v in [('ideas',brief),('profiles',profile),('queue','repospec')]:
            p=ROOT/k/name
            if p.exists() and p.read_text()!=v:raise RuntimeError('slug collision')
            p.write_text(v)
        pins=json.loads((ROOT/'pip_profiles.json').read_text()).get(profile,'Python standard library only')
        issue=f'Job {name}. CPython 3.12; available packages: {pins}.\nEngineering purpose: {brief}'
        for i in range(3):
            if (d/'foundation.txt').exists():break
            t,stop,u=chat([dict(role='system',content=FOUNDATION),dict(role='user',content=issue)],'d',16400,.46,True,budget=3300)
            (d/f'concept-{i}').write_text(t)
            s=parse(t)
            if not {'TICKET','CONTRACT','SCENARIOS'}<=s.keys() or stop!='stop':continue
            try:
                compile(s['SCENARIOS'],'jobs.py','exec');compile(s['CONTRACT'],'data_contract.py','exec')
                if 'def validate(' not in s['CONTRACT'] or 'def jobs(' not in s['SCENARIOS']:continue
            except SyntaxError:continue
            (d/'foundation.txt').write_text(serialized(s))
        s=parse((d/'foundation.txt').read_text())
        for i in range(3):
            if (d/'program.py').exists():break
            t,stop,u=chat([dict(role='system',content=IMPLEMENT),dict(role='user',content=issue+'\n\n'+s['TICKET']+'\n\nPublic data_contract.py:\n'+s['CONTRACT'])],'d',14500,.34,True,budget=3900)
            (d/f'implementation-{i}').write_text(t)
            code=parse(t).get('PROGRAM','')
            if not 'def recover(' in code or stop!='stop':continue
            try:compile(code,'recover.py','exec')
            except SyntaxError:continue
            (d/'program.py').write_text(code)
        code=(d/'program.py').read_text()
        if '__name__' not in code:code+=CLI
        if 'def observations(' in s['SCENARIOS']:raise ValueError('fixture has reserved observations function')
        data={'TICKET':s['TICKET'].rstrip()+'\n','FILE project/data_contract.py':s['CONTRACT'],
              'FILE fixed/recover.py':code,'FILE test/scenarios.py':s['SCENARIOS']+DRIVER,'FILE test/independent_checker.py':s['CONTRACT']}
        raw=ROOT/'rawrepo'/(name+'.txt')
        temp=raw.with_suffix('.witness-staging');temp.write_text(serialized(data));temp.replace(raw)
        print(time.strftime('%H:%M:%S'),'assembled',name,flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1600:])
with ThreadPoolExecutor(max_workers=32) as pool:list(pool.map(mainrow,(ROOT/'witness-briefs').read_text().splitlines()))
