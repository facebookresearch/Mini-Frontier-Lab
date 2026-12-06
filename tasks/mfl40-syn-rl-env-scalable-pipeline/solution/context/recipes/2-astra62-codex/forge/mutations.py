import ast,concurrent.futures as F
import hashlib,json,os,re,shutil,subprocess,sys,time,traceback
from api import ROOT,chat
from sections import parse
from refine import kindof,serialized
from sharedhash import digest
from desk import image_tag
SYS="""You are improving the behavioral coverage of an original command-line program, using mutation testing on disposable copies. Select ONE real documented domain rule whose effect could plausibly be missed by the existing crafted/seeded cases. Propose a small compiling mutation to the reference implementation that represents a realistic partial solution ignoring that one rule, while overall program structure, CLI and general behavior remain intact (e.g. first-vs-last tie at a genuine boundary, missing restart reset, confusing two legitimate cases). No tampering with tests, entrypoint, file paths, fixture names, seeds or data-dependent magic. Aim at substantive behavior, not untested errors or irrelevant formatting.

Also compose one small, independent, VALID known-answer input on which the original public requirement should distinguish the mutation. Compute the correct answer yourself from the public ticket or the explicitly normative companion/slow baseline. Do not read or invoke the candidate or copy the optimized algorithm to generate expected results. Show that the answer is uniquely specified, including tie rules. The fixture must be a successful JSON-on-stdout invocation; if there is no suitable one, use applicable=false. Return JSON with applicable, rule, before (unique EXACT contiguous program source), after (replacement span, copy indent/syntax carefully), fixture_python (one Python function def regression_case(): returning a standard case dictionary with name, files mapping RELATIVE filenames to serialized str or bytes, steps containing ONE dict with args as strings after the command, optional stdin, out='json' and an 'expect' equal to the actual independent expected JSON value). Put all imports and helpers inside that one function. No global code or external file access. For companion tasks you may import fixture_writer to construct a valid source input using the supplied normative writer. For other tasks use only the standard library. The fixture is run for real against the unchanged reference and the mutated copy before it might be added to the corpus. Keep it small, human-verifiable, in domain and in the same general CLI contract. Do not multiply unrelated edits."""
fields={'applicable':{'type':'boolean'},'rule':{'type':'string','maxLength':600},'before':{'type':'string'},'after':{'type':'string'},'fixture_python':{'type':'string'}}
fmt={'type':'json_schema','json_schema':{'name':'coverage_probe','schema':{'type':'object','properties':fields,'required':list(fields),'additionalProperties':False}}}
def dock(img,tests,program,name,driver,timeout):
    args=['docker','run','--rm','--network=none','--read-only','--cpus=2','--memory=2g','--pids-limit=90','--tmpfs','/tmp:rw,exec,mode=1777,size=400m','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','-v',f'{tests}:/tests:ro','-v',f'{program}:/usr/local/bin/{name}:ro',img,'python3','-B',driver]
    return subprocess.run(args,capture_output=True,timeout=timeout)
def check(t,k,typ):
    d=ROOT/'mutation-check'/t.name/k;d.mkdir(parents=True,exist_ok=True)
    def record(status,**kw):
        (d/'result.json').write_text(json.dumps(dict(status=status,version=k,**kw),indent=1))
        print(time.strftime('%H:%M:%S'),t.name,status,flush=True)
    try:
        task=d/'task';shutil.copytree(t,task,dirs_exist_ok=True)
        if digest(task)!=k:return
        prog=task/'solution'/t.name;code=prog.read_text()
        companion=task/'environment/work'/('legacy_codec.py' if typ=='source_prompt' else 'baseline.py')
        src=companion.read_text() if companion.is_file() else ''
        msg=f'User ticket:\n'+(task/'instruction.md').read_text()+'\nPublic canonical source/legacy code:\n'+src+'\nGeneral reference program to mutate:\n'+code+'\nPrivate current scenarios (do not duplicate existing inputs):\n'+(task/'tests/cases.py').read_text()
        p=d/'proposed.json'
        if p.exists():j=json.loads(p.read_text())
        else:
            txt,stop,_=chat([dict(role='system',content=SYS),dict(role='user',content=msg[:155000])],'d',7900,0.47,True,budget=2100,json_mode=fmt)
            j=json.loads(txt);p.write_text(json.dumps(j,indent=1))
        if not j['applicable']:record('not_applicable');return
        before=j['before']
        if not before.strip() or code.count(before)!=1 or before==j['after']:record('invalid_edit');return
        mutated=code.replace(before,j['after'],1);compile(mutated,'mutated','exec')
        alt=d/'changed-program';alt.write_text(mutated);alt.chmod(0o755)
        fixture=j['fixture_python'].strip()
        tree=ast.parse(fixture)
        if len(tree.body)!=1 or not isinstance(tree.body[0],ast.FunctionDef) or tree.body[0].name!='regression_case':record('invalid_case_definition');return
        tests=d/'probes';shutil.copytree(task/'tests',tests,dirs_exist_ok=True);tests.chmod(0o700)
        (tests/'mutation_case.py').write_text(fixture+'\n');shutil.copyfile(ROOT/'mut_witness.src',tests/'witness.py')
        img=image_tag(task/'environment')
        p1=dock(img,tests,alt,t.name,'/tests/verify.py',120)
        (d/'coverage.log').write_bytes((p1.stdout+p1.stderr)[-2700:])
        if p1.returncode:
            record('covered',rule=j['rule']);return
        # This candidate passes all existing checks. Require the new known-answer case to be real.
        oracle=dock(img,tests,prog,t.name,'/tests/witness.py',90)
        (d/'reference.log').write_bytes((oracle.stdout+oracle.stderr)[-3500:])
        if oracle.returncode:record('witness_not_confirmed',rule=j['rule']);return
        bad=dock(img,tests,alt,t.name,'/tests/witness.py',90)
        (d/'changed.log').write_bytes((bad.stdout+bad.stderr)[-3500:])
        if not bad.returncode:record('equivalent_on_witness',rule=j['rule']);return
        # A separately derived fixture distinguishes an actual partial solution to a stated rule.
        record('verified_gap',rule=j['rule'])
        lock=ROOT/'improvelocks'/t.name
        try:lock.mkdir()
        except FileExistsError:return
        try:
            current=ROOT/'reviewed'/t.name
            if not current.is_dir() or digest(current)!=k:return
            ver=ROOT/'revisions'/t.name/'final.txt';parts=parse(ver.read_text())
            prior=parts['SCENARIOS']
            if '_corpus_before_regression' in prior:return
            parts['SCENARIOS']=prior.rstrip()+'\n\n\n'+fixture+'\n\n\n_corpus_before_regression = cases\n\ndef cases():\n    yield from _corpus_before_regression()\n    yield regression_case()\n'
            merged=d/'updated.txt';merged.write_text(serialized(parts))
            b=subprocess.run([sys.executable,str(ROOT/'build_one.py'),typ,t.name,str(merged),str(d/'prepared'),str(d/'work')],capture_output=True)
            if b.returncode:
                (d/'build.error').write_bytes((b.stdout+b.stderr)[-2400:]);return
            if digest(current)!=k:return
            (d/'prior-source.txt').write_text(ver.read_text())
            os.rename(current,d/'prior-task')
            os.rename(d/'prepared'/t.name,current);ver.write_text(merged.read_text())
            (d/'added').write_text(digest(current))
        finally:lock.rmdir()
    except subprocess.TimeoutExpired:record('probe_timed_out')
    except Exception:(d/'error').write_text(traceback.format_exc()[-1400:])
def main():
    live={};seen=set()
    with F.ThreadPoolExecutor(max_workers=22) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda p:p.stat().st_mtime_ns):
                if t.name.startswith('.') or not (t/'task.toml').is_file():continue
                typ=(ROOT/'queue'/t.name).read_text().strip()
                if typ not in ('cli_prompt','perf_prompt','source_prompt'):continue
                k=digest(t);r=ROOT/'mutation-check'/t.name
                if k in seen or (r/k/'result.json').exists() or (ROOT/'improvelocks'/t.name).exists():continue
                if len(list(r.glob('*/result.json')))>=2 or list(r.glob('*/added')):continue
                q=ROOT/'qa'/t.name/(k+'.json')
                if not q.exists() or json.loads(q.read_text())['decision']!='accept':continue
                if len(live)>=22:break
                seen.add(k);live[pool.submit(check,t,k,typ)]=t.name
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(7)
if __name__=='__main__':main()
