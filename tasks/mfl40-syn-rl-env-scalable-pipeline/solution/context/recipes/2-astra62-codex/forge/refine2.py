import concurrent.futures as F,hashlib,json,os,re,shutil,subprocess,sys,time,traceback
from api import ROOT,chat
from sections import parse
from refine import kindof,serialized

def runbuild(slug,kind,blob):
    return subprocess.run([sys.executable,str(ROOT/'build_one.py'),kind,slug,str(blob),str(ROOT/'reviewed'),str(ROOT/'revwork')],stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
def apply_patch(base,raw):
    upd=parse(raw)
    if not upd:return False
    for k,v in upd.items():
        if v.strip() in ('DELETE','REMOVE') and k.startswith('FILE '):base.pop(k,None)
        else:base[k]=v
    return True
def run(slug):
    safe=ROOT/'refinelocks'/slug
    try:safe.mkdir()
    except FileExistsError:return
    ver=ROOT/'revisions'/slug;ver.mkdir(exist_ok=True)
    try:
        if (ROOT/'reviewed'/slug).is_dir():return
        kind,src=kindof(slug);raw=src.read_text();base=parse(raw);diag=""
        old=sorted([p for p in ver.glob('pass*') if re.fullmatch('pass[0-9]+',p.name)],key=lambda p:int(p.name[4:]))
        restore=False
        for p in old:
            if (p/'reply.txt').exists():
                if (p/'before.txt').exists():base=parse((p/'before.txt').read_text())
                if apply_patch(base,(p/'reply.txt').read_text()):restore=True
        # Accumulated repairs from any earlier uncompleted worker are reusable.
        attempted=sorted(ver.glob('r2-*'))
        for p in attempted:
            if (p/'merged.txt').exists():
                base=parse((p/'merged.txt').read_text());restore=True
        if restore:
            blob=ver/'resume.txt';blob.write_text(serialized(base))
            got=runbuild(slug,kind,blob)
            if got.returncode==0:
                (ver/'final.txt').write_text(blob.read_text())
                (ver/'record.json').write_text(json.dumps(dict(kind=kind,restored=True)))
                print(time.strftime('%H:%M:%S'),'RESTORED',slug,flush=True);return
            diag=got.stdout.decode(errors='replace')[-3000:]
        elif (ROOT/'candidates'/slug).exists():
            diag='The reference passed the current scenarios. Audit all semantic requirements, reference behavior and distinguishing coverage.'
        else:
            f=ROOT/'progress'/(slug+'.error');diag=f.read_text()[-3400:] if f.exists() else 'Draft awaiting verification.'
        auth=(ROOT/kind).read_text()
        if kind in ('source_prompt','perf_prompt'):auth+='\nFixture stage is now required.\n'+(ROOT/'scenario_prompt').read_text()
        if kind=='plan_prompt':auth+='\nFixture stage is now required.\n'+(ROOT/'plan_cases_prompt').read_text()
        if kind=='repospec' or kind=='plan_prompt':
            pf=(ROOT/'profiles'/slug).read_text()
            auth+='\nProfile '+pf+' with installed extras '+json.loads((ROOT/'pip_profiles.json').read_text()).get(pf,'none')
        brief=(ROOT/'ideas'/slug).read_text()
        for attempt in range(6):
            p=ver/('r2-'+str(time.time_ns()));p.mkdir()
            p.joinpath('diagnostic').write_text(diag)
            taskintro=('Perform a full usability/correctness/coverage review and fix the actual defect.' if attempt==0 and not restore else
                     'Fix the exact failed execution and any associated ticket/fixture discrepancy. You may OMIT unchanged TICKET and unchanged sources. Return only changed COMPLETE file bodies. Do not just explain what should change.')
            msg=f'Name {slug}, requested topic {brief}. {taskintro}\n\nObserved diagnostic from real container:\n{diag}\n\nProduction API and available libraries:\n{auth}\n\nCurrent source:\n{serialized(base) if base else raw}'
            if len(msg)>195000:msg=msg[:195000]
            think=(attempt==0 or attempt%3==2 or kind=='plan_prompt')
            resp,finish,usage=chat([dict(role='system',content=(ROOT/'refine_prompt').read_text()),dict(role='user',content=msg)],'d',19500 if think else 12500,0.32,think,budget=4000)
            (p/'reply.txt').write_text(resp)
            if finish!='stop' or not apply_patch(base,resp):
                diag='Output was incomplete or contained no usable section headers. Emit full changed sections with the exact markers. Previous error: '+diag[-2200:]
                continue
            merged=p/'merged.txt';merged.write_text(serialized(base))
            r=runbuild(slug,kind,merged)
            if r.returncode==0:
                (ver/'final.txt').write_text(merged.read_text())
                (ver/'record.json').write_text(json.dumps(dict(kind=kind,r2=attempt+1,usage=usage)))
                print(time.strftime('%H:%M:%S'),'REVIEWED',kind,slug,attempt+1,flush=True);return
            diag=r.stdout.decode(errors='replace')[-3500:]
            (p/'error').write_text(diag)
            print(time.strftime('%H:%M:%S'),'fix',slug,attempt+1,diag[-125:].replace('\n',' '),flush=True)
        (ver/'r2-exhausted').write_text(diag)
    except Exception:
        (ver/'r2-crash').write_text(traceback.format_exc()[-2000:])
        print('crash',slug,flush=True)
    finally:safe.rmdir()
def main():
    seen=set();live={}
    with F.ThreadPoolExecutor(max_workers=110) as pool:
        while True:
            ready={p.name for p in (ROOT/'candidates').iterdir() if (p/'task.toml').is_file()}|{p.stem for p in (ROOT/'progress').glob('*.error')}
            # Mix domain families and failure/success histories to avoid starvation.
            for slug in sorted(ready,key=lambda s:hashlib.sha256(s.encode()).digest()):
                if len(live)>=110:break
                if slug in seen or (ROOT/'reviewed'/slug).exists() or (ROOT/'revisions'/slug/'r2-exhausted').exists():continue
                seen.add(slug);live[pool.submit(run,slug)]=slug
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(3)
if __name__=='__main__':main()
