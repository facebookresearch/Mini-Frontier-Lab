import argparse, concurrent.futures as F, json, re, subprocess, sys, time, hashlib, os, shutil
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser()
P.add_argument("-j",type=int,default=64);P.add_argument("--src",default="candidates")
a=P.parse_args()
SYS=(ROOT/"audit_prompt").read_text()
PROG=ROOT/"progress"; HIST=ROOT/"history"; HIST.mkdir(exist_ok=True)
ALOG=ROOT/"auditlog"; ALOG.mkdir(exist_ok=True)
def reference(task):
    s=(task/"solution"/"solve.sh").read_text()
    m=re.search(r"<<'RSI_PROGRAM_EOF'\n(.*?)\nRSI_PROGRAM_EOF",s,flags=re.S)
    return m.group(1)
def ctl():
    try: return json.loads((ROOT/"ctl"/"audit.json").read_text())
    except Exception: return {}
def work(slug):
    task=ROOT/a.src/slug
    mark=PROG/f"{slug}.audit"
    try:
        inst=(task/"instruction.md").read_text()
        cut=inst.find("\n## Worked example and acceptance")
        ticket=inst[:cut].rstrip() if cut>0 else inst
        footer=inst[cut:] if cut>0 else ""
        cases=(task/"tests"/"cases.py").read_text()
        if len(cases)>14000: cases=cases[:14000]+"\n# [truncated]\n"
        extra=""
        for name in ("baseline.py","legacy_codec.py"):
            f=task/"environment"/"work"/name
            if f.exists(): extra+=f"\n=== PUBLIC FILE /work/{name} (shipped to the engineer) ===\n{f.read_text()[:8000]}\n"
        user=f"Command: /usr/local/bin/{slug}\n\n=== TICKET DRAFT ===\n{ticket}\n\n=== REFERENCE PROGRAM ===\n{reference(task)}\n\n=== FIXTURE GENERATOR ===\n{cases}\n{extra}"
        t=time.time()
        body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=user)],"d",16000,0.3,True,budget=4000)
        (ALOG/f"{slug}.txt").write_text(user+"\n\n######## MODEL ########\n"+body)
        m=re.search(r"===\s*TICKET\s*===\s*\n(.*?)(?:\n===\s*END\s*===|\Z)",body,flags=re.S)
        new=(m.group(1).strip() if m else "")
        if new.startswith("```"):
            new=re.sub(r"^```\w*\n","",new); new=re.sub(r"\n```\s*$","",new)
        ch=re.search(r"===\s*CHANGES\s*===\s*(.*?)(?====\s*TICKET)",body,flags=re.S)
        changes=(ch.group(1).strip() if ch else "")
        low=new.lower()
        bad=None
        if reason!="stop": bad="finish "+reason
        elif len(new)<0.85*len(ticket): bad=f"short {len(new)}/{len(ticket)}"
        elif f"/usr/local/bin/{slug}" not in new: bad="no command path"
        elif any(w in low for w in ("reference program","reference implementation","fixture generator","hidden check","hidden fixture","this audit")): bad="leak words"
        if bad:
            mark.write_text(json.dumps(dict(changed=False,bad=bad)))
            print(time.strftime("%H:%M:%S"),"AUDIT-KEEP",slug,bad,flush=True); return
        if (PROG/f"{slug}.qpass").exists():
            mark.write_text(json.dumps(dict(changed=False,bad="qpass"))); return
        (HIST/f"{slug}.ticket_pre_audit.md").write_text(ticket)
        for base in (ROOT/a.src/slug, ROOT/"work"/slug):
            if base.exists(): (base/"instruction.md").write_text(new.rstrip()+footer)
        mark.write_text(json.dumps(dict(changed=True,changes=changes[:1500],old=len(ticket),new=len(new))))
        print(time.strftime("%H:%M:%S"),"AUDITED",slug,len(ticket),"->",len(new),usage.get("completion_tokens"),round(time.time()-t),"|",changes[:140].replace("\n"," "),flush=True)
    except Exception as e:
        mark.write_text(json.dumps(dict(changed=False,bad=f"{type(e).__name__}: {e}"[:300])))
        print(time.strftime("%H:%M:%S"),"AERR",slug,type(e).__name__,str(e)[:200],flush=True)
inflight={}
with F.ThreadPoolExecutor(max_workers=300) as pool:
    while True:
        c=ctl()
        if c.get("stop"): break
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        free=c.get("j",a.j)-len(inflight)
        todo=[]
        if free>0 and not c.get("pause"):
            now=time.time()
            for d in sorted((ROOT/a.src).iterdir()):
                slug=d.name
                if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists() or slug in inflight: continue
                if (PROG/f"{slug}.audit").exists() or (PROG/f"{slug}.qpass").exists(): continue
                qf=ROOT/"xs"/"q"/f"{slug}.0.json"
                try: nl=(d/"solution"/"solve.sh").read_text().count("\n")
                except Exception: continue
                if qf.exists():
                    try:
                        if json.loads(qf.read_text()).get("ok"): continue
                    except Exception: pass
                    pr=0
                elif nl>=c.get("noq_lines",150): pr=1
                elif now-d.stat().st_mtime>c.get("maxwait",1200): pr=2
                else: continue
                todo.append((pr,-nl,slug))
            todo.sort()
            for pr,_,slug in todo[:free]:
                inflight[slug]=pool.submit(work,slug)
        time.sleep(7)
