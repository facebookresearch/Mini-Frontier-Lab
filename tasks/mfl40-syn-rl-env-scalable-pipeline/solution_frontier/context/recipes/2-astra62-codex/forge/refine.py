import argparse, concurrent.futures as F, hashlib,json,os,re,sys,threading,time,traceback
from pathlib import Path
from api import ROOT,chat
import package,sqlpack

from sections import parse as parsed
def serialized(sections):
    return '\n'.join('=== '+k+' ===\n'+text.rstrip()+'\n' for k,text in sections.items())
def kindof(slug):
    for b,p in (('raw2','cli_prompt'),('rawsql','sql_prompt'),('rawrepo','repospec'),('rawperf','perf_prompt'),('rawsource','source_prompt'),('rawplan','plan_prompt')):
        f=ROOT/b/(slug+'.txt')
        if f.exists():return p,f
    raise ValueError(slug)
def build(kind,slug,data):
    kw=dict(data=data,destination=ROOT/'reviewed',workspace=ROOT/'revwork')
    if kind=='cli_prompt':
        return package.build(slug,**kw)
    if kind=='sql_prompt':
        return sqlpack.build(slug,**kw)
    if kind=='repospec':
        import repopack
        return repopack.build(slug,**kw)
    import extrapack
    return extrapack.build(slug,kind,**kw)
def refine(slug,engine='d',cycles=5):
    marker=ROOT/'refinelocks'/slug
    try:
        marker.mkdir()
    except FileExistsError:return
    version=ROOT/'revisions'/slug;version.mkdir(exist_ok=True)
    try:
        if (ROOT/'reviewed'/slug).exists():return
        kind,path=kindof(slug)
        raw=path.read_text()
        base=parsed(raw)
        errpath=ROOT/'progress'/(slug+'.error')
        if (ROOT/'candidates'/slug).exists():
            diag="Reference executed on the supplied fixtures. Audit the contract, the implementation, and coverage for mismatches or shortcuts."
        else:
            diag=errpath.read_text()[-3000:] if errpath.exists() else "The candidate has not yet been packaged."
        prompt=(ROOT/'refine_prompt').read_text()
        auth=(ROOT/kind).read_text()
        brief=(ROOT/'ideas'/slug).read_text()
        for attempt in range(cycles):
            target=version/f'pass{attempt}'
            target.mkdir(exist_ok=True)
            if attempt:
                instructions="Repair the actual remaining execution problem below. Keep the already reviewed ticket and other sections unless clarification is needed. Output an entire replacement for each broken file/section. Supply the ticket as before."
            else:instructions="Perform full semantic review, coverage repair and alignment."
            if not base:current=raw
            else:current=serialized(base)
            prof=(ROOT/'profiles'/slug)
            project_profile=prof.read_text() if prof.exists() else ''
            msg=f"Task {slug}; technical brief: {brief}\nProfile: {project_profile}\n{instructions}\n\nObserved diagnostic:\n{diag}\n\nOriginal production constraints and exact expected output/fixture API:\n{auth}\n\nCurrent draft:\n{current}"
            if len(msg)>180000:raise ValueError('draft too large')
            (target/'before.txt').write_text(current)
            (target/'diagnostic.txt').write_text(diag)
            text,reason,usage=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],engine,20500,0.34,True)
            (target/'reply.txt').write_text(text)
            update=parsed(text)
            if reason!='stop' or not update or 'TICKET' not in update:
                diag=f"Your response did not supply complete sections (finish {reason}); return a complete === TICKET === and any corrected whole source sections using exact markers. Earlier diagnostic: "+diag[-2000:]
                continue
            base.update(update)
            assembled=serialized(base)
            try:
                build(kind,slug,assembled)
            except Exception as e:
                diag=traceback.format_exc()[-3200:]
                (target/'result.txt').write_text(diag)
                print(time.strftime('%H:%M:%S'),'fix again',slug,attempt+1,str(e)[-160:].replace('\n',' '),flush=True)
                continue
            (version/'final.txt').write_text(assembled)
            (version/'record.json').write_text(json.dumps(dict(attempts=attempt+1,kind=kind,usage=usage)))
            print(time.strftime('%H:%M:%S'),'REVIEWED',slug,attempt+1,flush=True)
            return
        (version/'exhausted').write_text(diag)
    except Exception:
        (version/'worker.error').write_text(traceback.format_exc()[-4800:])
        print(time.strftime('%H:%M:%S'),'CRASH',slug,flush=True)
    finally:
        marker.rmdir()
def main():
    P=argparse.ArgumentParser();P.add_argument('-j',type=int,default=64);P.add_argument('--engine',default='d');P.add_argument('--watch',action='store_true');P.add_argument('--kinds',nargs='*');P.add_argument('slugs',nargs='*')
    a=P.parse_args();inflight={};seen=set()
    with F.ThreadPoolExecutor(max_workers=a.j) as pool:
        while True:
            ready={d.name for d in (ROOT/'candidates').iterdir() if (d/'task.toml').is_file()}|{d.stem for d in (ROOT/'progress').glob('*.error')}
            if a.slugs:ready &= set(a.slugs)
            for s in sorted(ready, key=lambda s:((ROOT/'candidates'/s).is_dir(),s),reverse=True):
                if len(inflight)>=a.j:break
                if s in seen or (ROOT/'reviewed'/s).exists() or (ROOT/'revisions'/s/'exhausted').exists():continue
                try:p,_=kindof(s)
                except ValueError:continue
                if a.kinds and p not in a.kinds:continue
                seen.add(s);inflight[pool.submit(refine,s,a.engine)]=s
            for f in list(inflight):
                if f.done():f.result();del inflight[f]
            if not a.watch and not inflight:break
            time.sleep(2)
if __name__=='__main__':main()
