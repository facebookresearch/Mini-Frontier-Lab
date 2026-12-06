"""Rebuild flawed repository consumers around the real public project API in independently versioned checkouts."""
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,os,shutil,subprocess,sys,time,traceback
from pathlib import Path
from api import ROOT,chat
from sections import parse
from refine import serialized
from selection import qualified,read
from sharedhash import digest
from actuals import materials
from quality3 import FMT
BASE=ROOT/'consumer-rebuilds';BASE.mkdir(exist_ok=True)
SYS="""You are rebuilding a black-box acceptance consumer for a real, original terminal development exercise. A previous private consumer failed in an actual offline substrate checkout. Write a NEW test/scenarios.py that independently exercises the actual documented user entrypoints on diverse real data, including substantive corner cases the starter cannot implement, primary workflow and compatibility behavior. Reproduce all core requirements. Select solid data with predictable semantics, and normalize only incidental values such as paths/timestamps/pointers/explicitly unordered native IDs. Do not normalize answers away, introspect candidate sources, accept error output as correct or hardcode an observed answer into the application. NO user-visible references to private author directories. If the PUBLIC ticket demonstrably names the wrong path, correct it; if the actual reference or public layout needs a small real repair, give complete new changed file bodies. Preserve ALL important behavior, core request and difficulty. The current public files constitute the checkout; project/ and fixed/ are stripped by packaging and fixed overlays project only for the reference. Any file merely INSIDE project/ in this source is at the ROOT of the user's checkout. Do not assume project/ is a real Python package unless there is an actual nested directory; if public imports/ticket require package import project, move actual project files into project/project/ and fixed/project/ by emitting replacement sections and deleting old sections only where necessary. No offensive security, weapons or biological design.

Return === FILE test/scenarios.py === followed by its COMPLETE Python 3.12 source; optionally === TICKET === or other explicitly changed === FILE project/... ===, === FILE fixed/... === or === FILE test/... === sections, then === END ===. No bare auxiliary filename. DELETE as a file body removes that explicitly named file. Your test/scenarios.py must import from support import run and define observations(box), with no main: box is a pathlib.Path to the complete, ALREADY PREPARED writable checkout. support.run(argv, cwd=box, input=bytes_or_str, env={...}, timeout=90, check=True) returns subprocess.CompletedProcess with .stdout/.stderr BYTES. It runs as ordinary uid 65534 in box. The root verifier/generator runs outside it and CAN write input/test client files in box with Path.write_text/bytes; support.run chowns them. With check=True an exception means failure. With check=False inspect the genuine returncode and intended diagnosed behavior. Call actual candidate programs, library methods, selected language/compiler or declarative config via a real native consumer. For Python libraries embed a short independent client.py STRING to import the real code within the subprocess running in box. NEVER import candidate modules in the verifier process. Put Go main under e.g. box/'cmd/consumer' inside the module. Rust has no external cargo crates. Root cannot run initdb: initialize the temporary database directory UNDER box using run, with a singleton server on a private local socket and pg_ctl cleanup; use pg_config --bindir for binaries. Git repos must be owned by uid 65534 at command time. Avoid exact comparisons of native addresses, nondeterministic hashes, generated IDs, filesystem temp paths, uncontrolled times, non-JSON repr, system logs or native syntax invented by you. Additional hidden client files can be Path(__file__).with_name('filename') and copied to box before execution. NEVER read /solution, try to copy fixed/, or patch candidate code. In benchmarks for code maintenance passing means the candidate's ACTUAL behavior.

Yield at least 8 pairs (short specific name, JSON-compatible domain-specific observation made by the consumer, derived from real outputs), at least three observably different answers. Include several independently constructed/generated fixtures covering difficult interacting paths and legacy cases. Frozen gold comes from the validated reference so cases can simply observe the output instead of embedding trite asserted booleans. Observe real semantics and ensure starter's missing feature is exercised. For alternate valid formats/certificates, check semantic invariants and emit only canonical observations. If old test has useful independent edge cases retain coverage. Per-candidate process runs in an ordinary writable copy of the checkout; tests and gold are unavailable to it. Explicitly document anything you need that is not in the original user instructions. Test only publicly requested observables. Be concise; avoid constructing new unrelated product features, release notes or metadata. Answer multiple file bodies within one response."""
def snapshot(n):
    from workbench import choose_src
    kind,parts,src=choose_src(n)
    return parts,src
def inspect_final(task,key):
    d=ROOT/'qa'/task.name;d.mkdir(exist_ok=True)
    dst=d/(key+'.json')
    if dst.exists():return read(dst)
    s=materials(task)
    msg=(ROOT/'qa_prompt').read_text()+'\nUse the assembled paths and actual tested operations. Test responses run as an ordinary user. The oracle passed twice and untouched failed twice in the exact official offline check.'
    for _ in range(2):
        try:
            a,stop,u=chat([dict(role='system',content=msg),dict(role='user',content=s[:174000])],'d',6500,.24,True,budget=1700,json_mode=FMT)
            v=json.loads(a)
            if v['decision']=='repair' and not v['issues']:continue
            if v['decision']=='accept':v['issues']=[]
            v.update(task=task.name,hash=key,reviewer='independent actual assembled files')
            tmp=dst.with_suffix('.crnew');tmp.write_text(json.dumps(v,indent=1));tmp.replace(dst)
            return v
        except (OSError,ValueError,KeyError):continue
    return {}
def official(task,d):
    batch=ROOT/'admissions'/('set-cr-'+str(time.time_ns()))
    tasks=batch/'tasks';tasks.mkdir(parents=True)
    dest=tasks/task.name;shutil.copytree(task,dest)
    with (batch/'check.log').open('w') as fp:
        r=subprocess.run(['bash','/app/harness/check_tasks.sh',str(tasks),'','1'],stdout=fp,stderr=subprocess.STDOUT,timeout=1200)
    p=batch/'check_results'/task.name/'task.json';j=read(p,{})
    (d/'official.json').write_text(json.dumps({'receipt':str(p),'admitted':qualified(j)}))
    return dest,j
def author(n):
    d=BASE/n;d.mkdir(exist_ok=True)
    try:
        parts,src=snapshot(n);(d/'original').write_text(str(src))
        prof=(ROOT/'profiles'/n).read_text().strip();tech=json.loads((ROOT/'profiles.json').read_text())[prof]
        pins=json.loads((ROOT/'pip_profiles.json').read_text()).get(prof,'no Python extras')
        public=serialized({k:v for k,v in parts.items() if k=='TICKET' or k.startswith(('FILE fixed/','FILE project/'))})
        tracefiles=[p for p in [ROOT/'progress'/(n+'.error'),*(ROOT/'rescue'/n).glob('pass-*/failure'),*(ROOT/'revisions'/n).glob('r2-*/error')] if p.is_file()]
        trace=max(tracefiles,key=lambda p:p.stat().st_mtime).read_text()[-3600:] if tracefiles else 'No working consumer available.'
        core=(ROOT/'ideas'/n).read_text()
        req=f'Original real project: {n}. Purpose {core}.\nTools actually installed: {tech}; {pins}. Current public files and reference overlays:\n'+public+'\nActual prior failure:\n'+trace+'\nPreviously attempted private probes for feature coverage, supersede their layout mistakes:\n'+parts.get('FILE test/scenarios.py','')[:12000]
        for i in range(3):
            a=d/('pass-'+str(i));a.mkdir(exist_ok=True)
            saved=a/'reply.txt'
            if not saved.exists():
                answer,stop,u=chat([dict(role='system',content=SYS),dict(role='user',content=req[:165000])],'d',16000,.34,True,budget=2600)
                saved.write_text(answer)
                if stop!='stop':continue
            patch=parse(saved.read_text())
            if 'SCENARIOS' in patch and 'FILE test/scenarios.py' not in patch:patch['FILE test/scenarios.py']=patch.pop('SCENARIOS')
            if 'FILE test/scenarios.py' not in patch or 'def observations(' not in patch['FILE test/scenarios.py']:continue
            cur=dict(parts)
            for k,s in patch.items():
                if k=='TICKET' or k.startswith(('FILE project/','FILE fixed/','FILE test/')):
                    if s.strip()=='DELETE':cur.pop(k,None)
                    else:cur[k]=s
            blob=a/'source.txt';blob.write_text(serialized(cur));packed=a/'packed'
            q=subprocess.run([sys.executable,str(ROOT/'build_one.py'),'repospec',n,str(blob),str(packed),str(a/'work')],capture_output=True,timeout=450)
            if q.returncode:
                err=(q.stdout+q.stderr).decode(errors='replace')[-4300:]
                (a/'build.error').write_text(err);req='Fix the specific error in your replacement consumer while preserving actual behavior and data coverage. Complete updated test/scenarios.py is still required.\n'+req.split('Previously attempted private probes')[0]+'\nYour last private test and optional fixes:\n'+serialized(patch)[:32000]+'\nObserved actual clean-checkout failure:\n'+err
                parts=cur
                continue
            dest,r=official(packed/n,a)
            if qualified(r):
                key=digest(dest);qa=inspect_final(dest,key)
                print(time.strftime('%H:%M:%S'),n,'official pass',qa.get('decision'),flush=True)
                if qa.get('decision')=='accept':
                    from contract_review import inspect
                    inspect(dest,key,'d')
                    (d/'validated').write_text(key);return
                req='Repair the exact public contract and testing defect, preserving distinct technical scope.\n'+req.split('Previously attempted private probes')[0]+'\nPrevious tested consumer and patches:\n'+serialized(patch)[:32000]+'\nIndependent review found:\n'+json.dumps(qa.get('issues'))
            else:
                fail='official oracle '+str(r.get('oracle'))+' untouched '+str(r.get('nop'))+' probes '+str(r.get('probes'))
                logs=Path(r.get('path') or dest).parents[1]/'check_results'/n
                for p in logs.rglob('test-output.txt'):
                    if 'oracle' in str(p):fail+='\n'+p.read_text(errors='replace')[-1000:];break
                req='Fix the actual failure in the clean project. If the untouched starter passed, identify the exact substantial absent feature and probe it or repair the legitimate legacy baseline and preserve its prior operations.\n'+req.split('Previously attempted private probes')[0]+'\nPrevious consumer and patches:\n'+serialized(patch)[:30000]+'\n'+fail
            parts=cur
        (d/'ended').touch()
    except Exception:(d/'error').write_text(traceback.format_exc()[-2200:])
def main():
    rows=read(ROOT/'selection'/'rows.json',[]);has={r['name'] for r in rows if not r['flags']}
    weights={p:0 for p in 'git fs postgres pdf fonts elf rotation unixpack extimg nginx rstats make libevent libuv llvm proc certs fortran jdk sqlitec'.split()}
    ns=[]
    for q in (ROOT/'rawrepo').glob('*.txt'):
        n=q.stem
        if n in has or (BASE/n).exists() or (ROOT/'witness-work'/n).exists():continue
        prof=(ROOT/'profiles'/n).read_text().strip()
        ok=(ROOT/'reviewed'/n/'instruction.md').is_file()
        count=len(list((ROOT/'revisions'/n).glob('r2-*/error')))
        ns.append(((0 if prof in weights else 1,0 if count>=2 else 1,ok,hashlib.sha256(n.encode()).hexdigest()),n))
    with ThreadPoolExecutor(max_workers=50) as pool:
        list(pool.map(author,[n for score,n in sorted(ns)[:105]]))
if __name__=='__main__':main()
