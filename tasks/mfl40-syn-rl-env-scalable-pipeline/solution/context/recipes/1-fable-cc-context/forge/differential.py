import argparse, concurrent.futures as F, json, re, subprocess, sys, time, hashlib, os, shutil
from pathlib import Path
from api import chat, ROOT
from sections import parse
P=argparse.ArgumentParser()
P.add_argument("-j",type=int,default=48);P.add_argument("--rounds",type=int,default=2);P.add_argument("--maxsamples",type=int,default=3);P.add_argument("--src",default="candidates")
a=P.parse_args()
SYS=(ROOT/"diff_prompt").read_text()
PROG=ROOT/"progress"; HIST=ROOT/"history"; HIST.mkdir(exist_ok=True)
DLOG=ROOT/"difflog"; DLOG.mkdir(exist_ok=True)
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def evidence(task,slug,prog):
    cmd=['docker','run','--rm','--network=none','--memory=2g','--pids-limit=256','--cpus=2',
         '-v',f'{task}/tests:/tests:ro','-v',f'{prog}:/usr/local/bin/{slug}:ro','-v',f'{task}/environment/work:/work:ro','-v',f'{ROOT}/diffcase.py:/diffcase.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','/diffcase.py']
    p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=600)
    if p.returncode: raise RuntimeError("diffcase: "+p.stderr.decode(errors='replace')[-400:])
    return json.loads(p.stdout.decode().strip().splitlines()[-1])
def reference(task,slug):
    s=(task/"solution"/"solve.sh").read_text()
    m=re.search(r"<<'RSI_PROGRAM_EOF'\n(.*?)\nRSI_PROGRAM_EOF",s,flags=re.S)
    return m.group(1)
def state(slug):
    f=PROG/f"{slug}.diff"
    try: return json.loads(f.read_text())
    except Exception: return {"rounds":0,"done":[]}
def save(slug,st): (PROG/f"{slug}.diff").write_text(json.dumps(st))
def work(slug,rec,recname,cur):
    task=ROOT/a.src/slug
    st=state(slug)
    try:
        key=f"{recname}:{cur}"
        nsamples=len([f for f in (ROOT/"xs"/"d").glob(f"{slug}.*.json") if re.fullmatch(re.escape(slug)+r"\.\d+\.json",f.name)])
        def bump_or_final(why):
            wf=ROOT/"ctl"/"want_d"/slug
            if why in ("candidate","badrev"):
                # reviewer found the ticket clear for this behaviour: ticket is final; one more blind sample for evidence
                (PROG/f"{slug}.final").write_text(why)
                if nsamples<2: wf.write_text(str(nsamples+1))
            elif nsamples<a.maxsamples:
                wf.write_text(str(nsamples+1))
            else:
                (PROG/f"{slug}.final").write_text(why)
        if not rec.get("prog") and not (ROOT/"xprog"/"d"/f"{slug}.{rec['i']}.py").exists():
            st["done"].append(key); save(slug,st); bump_or_final("nocode"); print(time.strftime("%H:%M:%S"),"NOCODE",slug,flush=True); return
        prog=rec.get("prog") or str(ROOT/"xprog"/"d"/f"{slug}.{rec['i']}.py")
        ev=evidence(task,slug,prog)
        if not ev["failing"]:
            st["done"].append(key); save(slug,st); bump_or_final("flaky"); print(time.strftime("%H:%M:%S"),"NOFAIL",slug,flush=True); return
        if st["rounds"]>=a.rounds:
            st["done"].append(key); save(slug,st); (PROG/f"{slug}.final").write_text("rounds"); print(time.strftime("%H:%M:%S"),"FINAL",slug,"rounds exhausted",len(ev["failing"]),"/",ev["total"],flush=True); return
        inst=(task/"instruction.md").read_text()
        cut=inst.find("\n## Worked example and acceptance")
        ticket=inst[:cut].rstrip() if cut>0 else inst
        footer=inst[cut:] if cut>0 else ""
        user=f"Command: /usr/local/bin/{slug}\n\n=== TICKET ===\n{ticket}\n\n=== REFERENCE PROGRAM ===\n{reference(task,slug)}\n\n=== EVIDENCE ({len(ev['failing'])} of {ev['total']} hidden fixtures differ) ===\n{ev['report']}\n"
        body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=user)],"d",16000,0.3,True,budget=4000)
        m=re.search(r"===\s*VERDICT\s*===\s*(\w+)",body)
        verdict=m.group(1).upper() if m else "?"
        rs=re.search(r"===\s*REASON\s*===\s*(.*?)(?====|\Z)",body,flags=re.S)
        why=(rs.group(1).strip() if rs else "")[:300]
        (DLOG/f"{slug}.{st['rounds']}.{int(time.time())}.txt").write_text(user+"\n\n######## MODEL ########\n"+body)
        if verdict=="TICKET":
            t=re.search(r"===\s*TICKET\s*===\s*\n(.*?)(?:\n===\s*END\s*===|\Z)",body,flags=re.S)
            new=(t.group(1).strip() if t else "")
            if new.startswith("```"):
                new=re.sub(r"^```\w*\n","",new); new=re.sub(r"\n```\s*$","",new)
            if reason=="stop" and len(new)>=0.85*len(ticket) and f"/usr/local/bin/{slug}" in new and "reference" not in new.lower().replace("cross-reference","").replace("reference count","").replace("references","") :
                (HIST/f"{slug}.ticket{st['rounds']}.md").write_text(ticket)
                st["rounds"]+=1; st["done"].append(key); save(slug,st)
                for base in (ROOT/a.src/slug, ROOT/"work"/slug):
                    if base.exists(): (base/"instruction.md").write_text(new.rstrip()+footer)
                if st["rounds"]>=a.rounds: (PROG/f"{slug}.final").write_text("revised")
                print(time.strftime("%H:%M:%S"),"REVISED",slug,"round",st["rounds"],len(ev["failing"]),"/",ev["total"],"|",why[:160].replace("\n"," "),flush=True)
                return
            verdict="BADREV"
        st["done"].append(key); save(slug,st)
        if verdict=="CANDIDATE":
            bump_or_final("candidate")
        else:
            st["rounds"]+=1; save(slug,st); bump_or_final("badrev")
        print(time.strftime("%H:%M:%S"),verdict,slug,len(ev["failing"]),"/",ev["total"],"|",why[:160].replace("\n"," "),flush=True)
    except Exception as e:
        st["done"].append(f"{recname}:{cur}"); st["rounds"]+=1; save(slug,st)
        print(time.strftime("%H:%M:%S"),"DERR",slug,type(e).__name__,str(e)[:200],flush=True)
inflight={}
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    while True:
        for d in sorted((ROOT/a.src).iterdir()):
            slug=d.name
            if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists(): continue
            if slug in inflight and not inflight[slug].done(): continue
            if (PROG/f"{slug}.final").exists() or (PROG/f"{slug}.qpass").exists() or not (PROG/f"{slug}.audit").exists(): continue
            try: cur=dg(d)
            except Exception: continue
            recs=[]
            for f in (ROOT/"xs"/"d").glob(f"{slug}.*.json"):
                if not re.fullmatch(re.escape(slug)+r"\.\d+\.json",f.name): continue
                try: r=json.loads(f.read_text())
                except Exception: continue
                ok_valid=(r.get("dg")==cur) if "dg" in r else f.stat().st_mtime>(d/"instruction.md").stat().st_mtime
                if ok_valid: recs.append((f.name,r))
            if not recs or any(r.get("ok") for _,r in recs): continue
            st=state(slug)
            pending=[(n,r) for n,r in recs if f"{n}:{cur}" not in st["done"]]
            if not pending: continue
            # wait until all wanted samples for this digest are in before acting on the newest failure
            n,r=sorted(pending)[-1]
            inflight[slug]=pool.submit(work,slug,r,n,cur)
        time.sleep(8)
