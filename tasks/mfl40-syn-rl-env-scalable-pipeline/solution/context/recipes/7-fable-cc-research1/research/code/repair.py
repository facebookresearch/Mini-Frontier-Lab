import argparse, concurrent.futures as F, time, json, re, sys, traceback
from pathlib import Path
from api import chat,ROOT
from sections import parse
P=argparse.ArgumentParser()
P.add_argument("--engines",default="q,d,d");P.add_argument("-j",type=int,default=64);P.add_argument("--raw",default="raw");P.add_argument("--once",action="store_true");P.add_argument("--prompt",default="repair_prompt");P.add_argument("--budget",type=int,default=3500);P.add_argument("--max",type=int,default=22000)
a=P.parse_args()
engines=a.engines.split(",")
prompt=(ROOT/a.prompt).read_text()
FIRST={"rawperf":"BASELINE","rawplan":"CONTRACT"}.get(a.raw)
def rounds(slug):
    p=ROOT/"progress"/(slug+".rounds")
    return int(p.read_text()) if p.exists() else 0
def work(slug):
    r=rounds(slug)
    raw=ROOT/a.raw/(slug+".txt"); err=ROOT/"progress"/(slug+".error")
    try:
        draft=raw.read_text(); error=err.read_text()
        sec=parse(draft,first=FIRST)
        eng=engines[min(r,len(engines)-1)]
        user="Executable /usr/local/bin/%s.\n\n"%slug+"\n".join(f"=== {k} ===\n{v}" for k,v in sec.items())+"\n\n=== OBSERVED ERROR ===\n"+error[-3500:]
        t=time.time()
        if eng=="q":
            body,reason,usage,_=chat([dict(role="system",content=prompt),dict(role="user",content=user)],"q",30000,0.5,True)
        else:
            body,reason,usage,_=chat([dict(role="system",content=prompt),dict(role="user",content=user)],"d",a.max,0.5,True,budget=a.budget)
        new=parse(body)
        new={k:v for k,v in new.items() if k in ("TICKET","PROGRAM","SCENARIOS","BASELINE","COMPANION","CONTRACT")}
        (ROOT/"progress"/(slug+".rounds")).write_text(str(r+1))
        if not new or reason=="length":
            print(time.strftime("%H:%M:%S"),"REPAIR-EMPTY",slug,eng,reason,usage.get("completion_tokens"),flush=True)
            # touch raw so that the packager re-tries and re-creates the error (bounded by rounds)
            err.write_text(error); return
        sec.update(new)
        (ROOT/"history").mkdir(exist_ok=True)
        (ROOT/"history"/f"{slug}.r{r}.txt").write_text(draft)
        err.unlink(missing_ok=True)
        tmp=raw.with_suffix(".writing"); tmp.write_text("\n".join(f"=== {k} ===\n{v}" for k,v in sec.items())); tmp.replace(raw)
        print(time.strftime("%H:%M:%S"),"REPAIRED",slug,eng,"round",r+1,sorted(new),usage.get("completion_tokens"),round(time.time()-t),flush=True)
    except Exception as e:
        (ROOT/"progress"/(slug+".rounds")).write_text(str(r+1))
        print(time.strftime("%H:%M:%S"),"REPAIR-ERR",slug,type(e).__name__,str(e)[:200],flush=True)
inflight={}
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    while True:
        for err in sorted((ROOT/"progress").glob("*.error")):
            slug=err.stem
            if slug in inflight and not inflight[slug].done(): continue
            if rounds(slug)>=len(engines): continue
            raw=ROOT/a.raw/(slug+".txt")
            if not raw.exists(): continue
            if (ROOT/"candidates"/slug).exists(): continue
            # only repair when the error is newer than the raw draft (i.e. produced from the current draft)
            try:
                if err.stat().st_mtime_ns < raw.stat().st_mtime_ns: continue
            except FileNotFoundError: continue
            inflight[slug]=pool.submit(work,slug)
        if a.once and all(f.done() for f in inflight.values()): break
        time.sleep(3)
