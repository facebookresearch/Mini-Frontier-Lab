import concurrent.futures as F
import json, os, re, shutil, subprocess, sys, time, traceback
from api import ROOT,chat
from refine import kindof,serialized
from sections import parse
from sharedhash import digest

SYS="""Reconcile a failed original Harbor engineering task against a real offline execution diagnostic. You are maintaining the author source. Make the smallest effective patches to the correct source, not explanations. You will get named sections and the real traceback. Return JSON {"edits":[{"section":"exact name","before":"exact old contiguous text in that section","after":"full replacement for just that span"},...]}. Copy 'before' literally, including indentation and newlines; normally choose compact unique spans. You may add a new explicitly named FILE section with empty before if necessary. A section can receive multiple disjoint edits. Do not rewrite whole unrelated files.

Fix the underlying cause while retaining the ticket's substantive promise, generality, original intended difficulty and all important distinguishing cases. If a fixture asserts an incorrect mathematical result, derive the correct value or construct another equally discriminating valid fixture from independent logical data. For a broken reference algorithm correct the algorithm. Do not turn tests into no-ops, accept invalid programs, blindly rewrite expected outputs to the observed ones, suppress failures, drop performance requirements or hard-code the generated examples. Candidate outputs always run as an ordinary user, not as the verifier. Use component-specific real domain knowledge. The finished project must run offline deterministically and still fail without an agent's changes.

Repository convention: each FILE project/path becomes /work/path; FILE fixed/path overlays that same /work/path ONLY for the reference. Box in observations(box) is already the writable checkout containing selected candidate files. Tests must never access fixed/ or manually apply author fixes. They may read an explicitly supplied extra test client from Path(__file__).parent, and write it inside box, then invoke support.run. For Go clients use a real module subdirectory if needed to avoid mixing main and library. For deployments, use only profile libraries. For CLI case dictionaries: steps have args, stdin, out (a literal comparison MODE), check (path -> literal comparison mode), rc, expect (independent stdout JSON, where appropriate). Planner feasible witnesses must be validated by common public score, and the reference must actually achieve the optimum. Public instructions should require only actual engineer-facing files and capabilities."""
schema={'type':'object','properties':{'edits':{'type':'array','maxItems':15,'items':{'type':'object','properties':{'section':{'type':'string'},'before':{'type':'string'},'after':{'type':'string'}},'required':['section','before','after'],'additionalProperties':False}}},'required':['edits'],'additionalProperties':False}
fmt={'type':'json_schema','json_schema':{'name':'source_repair','schema':schema}}
def apply(base,edits):
    result=dict(base)
    for e in edits:
        k,a,b=e['section'].strip(),e['before'],e['after']
        if k not in result:
            if a or not k.startswith('FILE '):raise ValueError(f'unknown section {k}')
            result[k]=b
        elif not a or result[k].count(a)!=1:
            raise ValueError(f'exact match failed in {k}: {a[:180]!r}')
        else:result[k]=result[k].replace(a,b,1)
    return result
def clean_trace(s):
    lines=s.strip().splitlines()
    return '\n'.join(line if len(line)<650 else line[:380]+' .. '+line[-140:] for line in lines)[-3900:]
def rescue(name):
    d=ROOT/'rescue'/name;d.mkdir(parents=True,exist_ok=True)
    lock=ROOT/'refinelocks'/name
    try:lock.mkdir()
    except FileExistsError:return
    try:
        if (ROOT/'reviewed'/name/'task.toml').exists():return
        ver=ROOT/'revisions'/name;kind,raw=kindof(name)
        prev=sorted(ver.glob('r2-*/merged.txt'))
        source=prev[-1] if prev else raw
        base=parse(source.read_text())
        diag=clean_trace((ver/'r2-exhausted').read_text())
        original=diag
        for it in range(7):
            p=d/f'pass-{it}';p.mkdir(exist_ok=True)
            if (p/'merged.txt').exists() and (p/'failure').exists():
                base=parse((p/'merged.txt').read_text());diag=clean_trace((p/'failure').read_text());continue
            msg='Task '+name+'. Author kind '+kind+'. Technical issue brief:\n'+(ROOT/'ideas'/name).read_text()+'\n\nExecution diagnostic:\n'+diag+'\n\nAll current sections (use the exact section names appearing after ===):\n'+serialized(base)
            if len(msg)>164000:msg=msg[:164000]
            text,stop,u=chat([dict(role='system',content=SYS),dict(role='user',content=msg)],'d',11000,0.30,True,budget=2500,json_mode=fmt)
            (p/'patch.json').write_text(text)
            try:
                if stop!='stop':raise ValueError('patch truncated')
                edits=json.loads(text)['edits']
                if not edits:raise ValueError('no edits')
                updated=apply(base,edits)
            except ValueError as exc:
                diag=diag[-2800:]+'\nLast attempted patch did not apply: '+str(exc)+'. Read the exact current source. Use several shorter unique spans including correct indentation, or replace a single unique line.';continue
            base=updated
            src=p/'merged.txt';src.write_text(serialized(base))
            result=subprocess.run([sys.executable,str(ROOT/'build_one.py'),kind,name,str(src),str(p/'built'),str(p/'work')],capture_output=True)
            if result.returncode:
                diag=clean_trace((result.stdout+result.stderr).decode(errors='replace'))
                (p/'failure').write_text(diag)
                continue
            # Publish only once the working reference and substantive fixtures execute.
            dest=ROOT/'reviewed'/name
            if dest.exists():return
            shutil.copyfile(src,ver/'final.txt')
            (ver/'record.json').write_text(json.dumps({'kind':kind,'localized_repairs':it+1}))
            os.rename(p/'built'/name,dest)
            (d/'done').write_text(digest(dest))
            print(time.strftime('%H:%M:%S'),'recovered',name,it+1,flush=True)
            return
        (d/'exhausted').write_text(diag)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1700:])
    finally:lock.rmdir()
def main():
    (ROOT/'rescue').mkdir(exist_ok=True);active={};seen=set()
    with F.ThreadPoolExecutor(max_workers=46) as p:
        while True:
            for f in sorted((ROOT/'revisions').glob('*/r2-exhausted'),key=lambda f:f.stat().st_mtime_ns):
                n=f.parent.name
                if n in seen or (ROOT/'refinelocks'/n).exists() or (ROOT/'reviewed'/n).exists() or (ROOT/'rescue'/n/'exhausted').exists():continue
                if len(active)>=46:break
                seen.add(n);active[p.submit(rescue,n)]=n
            for f in list(active):
                if f.done():f.result();del active[f]
            time.sleep(6)
if __name__=='__main__':main()
