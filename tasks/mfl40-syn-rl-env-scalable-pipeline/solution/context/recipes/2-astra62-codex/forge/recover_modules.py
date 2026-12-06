"""Recover whole compilable model output modules despite optional Markdown wrapping, then actually run them."""
import ast,concurrent.futures,hashlib,json,os,re,shutil,subprocess,sys,time,traceback
from pathlib import Path
from api import ROOT
from base import ensure
from sections import parse
from refine import serialized
from sharedhash import digest
D=ROOT/'module-recovery';D.mkdir(exist_ok=True)
def constant(path,name):
    tree=ast.parse(path.read_text())
    return next(ast.literal_eval(v.value) for v in tree.body if isinstance(v,ast.Assign) and any(isinstance(t,ast.Name) and t.id==name for t in v.targets))
CLI=constant(ROOT/'witness_author.py','CLI')
DRIVER=constant(ROOT/'witness_author.py','DRIVER')
WDRIVE=constant(ROOT/'scale_author.py','DRIVE')
def extract(path,section,fn):
    raw=path.read_text();parts=parse(raw)
    pattern=r'(?ms)^\s*```(?:python3?|py)?[ \t]*\n(.*?)^\s*```[ \t]*(?:\n|$)'
    variants=[parts.get(section,'')]+list(reversed(re.findall(pattern,raw)))+[raw.strip()]
    for s in variants:
        s=s.strip()
        try:
            t=ast.parse(s)
            if not any(isinstance(n,ast.FunctionDef) and n.name==fn for n in t.body):continue
            import_line=False;ls=s.splitlines(keepends=True)
            for n in reversed(t.body):
                if isinstance(n,ast.If) and isinstance(n.test,ast.Compare) and isinstance(n.test.left,ast.Name) and n.test.left.id=='__name__':
                    del ls[n.lineno-1:n.end_lineno]
            return ''.join(ls).rstrip()+'\n'
        except (SyntaxError,TypeError,ValueError):continue
def build(n,kind,src,d):
    blob=d/'source.txt';blob.write_text(serialized(src))
    p=subprocess.run([sys.executable,str(ROOT/'build_one.py'),kind,n,str(blob),str(d/'packed'),str(d/'work')],capture_output=True,timeout=430)
    if p.returncode:
        msg=(p.stdout+p.stderr)[-4200:].decode(errors='replace');(d/'build.error').write_text(msg)
        target=ROOT/('rawrepo' if kind=='repospec' else 'rawperf')/(n+'.txt')
        if not target.exists():
            tmp=d/'original-recovered';tmp.write_text(blob.read_text());os.replace(tmp,target)
            err=ROOT/'progress'/(n+'.error')
            if not err.exists():err.write_text(msg)
        return
    task=d/'packed'/n
    if (ROOT/'reviewed'/n/'task.toml').exists():return
    lock=ROOT/'refinelocks'/n
    try:lock.mkdir()
    except FileExistsError:
        # An active repair can finish independently. Preserve a real tested
        # alternative and verify its complete contents first.
        from cleanroom import official,inspect_final
        from selection import qualified
        checked,r=official(task,d)
        if qualified(r):
            k=digest(checked);qa=inspect_final(checked,k)
            if qa.get('decision')=='accept':
                from contract_review import inspect
                inspect(checked,k,'d')
        return
    try:
        ver=ROOT/'revisions'/n;ver.mkdir(exist_ok=True)
        (ver/'final.txt').write_text(blob.read_text())
        (ROOT/('rawrepo' if kind=='repospec' else 'rawperf')/(n+'.txt')).write_text(blob.read_text())
        if not (ROOT/'reviewed'/n).exists():os.rename(task,ROOT/'reviewed'/n)
        print(time.strftime('%H:%M:%S'),n,'recovered validated module',flush=True)
    finally:lock.rmdir()
def handle(n,f,kind):
    stamp=hashlib.sha256(f.read_bytes()).hexdigest()[:15];d=D/n/stamp;d.mkdir(parents=True,exist_ok=True)
    try:
        h=f.parent
        if kind=='repospec':
            code=extract(f,'PROGRAM','recover')
            if not code:return
            parts=parse((h/'foundation.txt').read_text())
            cases=parts['SCENARIOS'];contract=parts['CONTRACT']
            # Produce the public worked example using an independently planted
            # construction in the corresponding pinned substrate interpreter.
            (d/'craft.py').write_text(cases+'\n')
            (d/'data_contract.py').write_text(contract)
            example="import json; from craft import jobs; from data_contract import validate; _,job,known=next(iter(jobs())); assert validate(job,known) is True; print(json.dumps([job,known],allow_nan=False))"
            profile=(ROOT/'profiles'/n).read_text().strip()
            p=subprocess.run(['docker','run','--rm','--read-only','--network=none','--cpus=2','--memory=2g','-v',str(d)+':/craft:ro','-w','/craft','-e','PYTHONDONTWRITEBYTECODE=1','-e','OPENBLAS_NUM_THREADS=1',ensure(profile),'python3','-c',example],capture_output=True,timeout=100)
            if p.returncode:
                (d/'example.error').write_bytes(p.stderr[-1700:])
            snip={'TICKET':parts['TICKET'],'FILE project/data_contract.py':contract,'FILE fixed/recover.py':code+CLI,'FILE test/scenarios.py':cases+DRIVER,'FILE test/independent_checker.py':contract}
            if not p.returncode and len(p.stdout)<180000:
                job,res=json.loads(p.stdout)
                snip['FILE project/example.json']=json.dumps(job,indent=1)+'\n'
                snip['FILE project/example-result.json']=json.dumps(res,indent=1)+'\n'
                snip['TICKET']=snip['TICKET'].rstrip()+'\n\nThe supplied `/work/example.json` has one valid response in `/work/example-result.json`.\n'
            build(n,kind,snip,d)
        else:
            code=extract(f,'SCENARIOS','jobs')
            if not code:return
            s=parse((h/'author.txt').read_text());s['SCENARIOS']=code+WDRIVE
            build(n,kind,s,d)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1400:])
def main():
    jobs={};seen=set()
    with concurrent.futures.ThreadPoolExecutor(max_workers=22) as pool:
        while True:
            cand=[]
            for area,pattern,kind,pre in [('witness-work','implementation-*','repospec','foundation.txt'),('scale-work','input-*','perf_prompt','author.txt')]:
                for p in (ROOT/area).glob('*/'+pattern):
                    n=p.parent.name
                    if p in seen or not p.parent.joinpath(pre).exists() or (ROOT/'reviewed'/n/'task.toml').exists():continue
                    if kind=='perf_prompt' and (ROOT/'rawperf'/(n+'.txt')).exists():continue
                    cand.append((p.stat().st_mtime,p,n,kind))
            for _,p,n,kind in sorted(cand):
                if len(jobs)>=22:break
                seen.add(p);jobs[pool.submit(handle,n,p,kind)]=n
            for f in list(jobs):
                if f.done():f.result();del jobs[f]
            time.sleep(5)
if __name__=='__main__':main()
