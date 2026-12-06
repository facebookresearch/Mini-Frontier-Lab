import argparse, concurrent.futures as F, json, re, subprocess, sys, time, traceback, hashlib, os, shutil
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser()
P.add_argument("--engine",default="q");P.add_argument("-j",type=int,default=96);P.add_argument("--src",default="candidates")
a=P.parse_args()
E=a.engine
OUT=ROOT/"xs"/E; OUT.mkdir(parents=True,exist_ok=True)
PROG=ROOT/"xprog"/E; PROG.mkdir(parents=True,exist_ok=True)
OLD=ROOT/"xs_old"; OLD.mkdir(exist_ok=True)
CTL=ROOT/"ctl"/f"{E}.json"
SYS="You are an expert software engineer. Implement the command described in the ticket as ONE self-contained Python 3.12 program using only the standard library. Follow every rule of the ticket exactly; the program will be checked black-box against many unseen inputs. Think carefully, then output ONLY the complete program inside a single ```python fenced block, starting with #!/usr/bin/env python3."
def public_text(task):
    t=(task/"instruction.md").read_text()
    work=task/"environment"/"work"
    parts=[t,"\n\n----- /work/EXAMPLE.md -----\n",(work/"EXAMPLE.md").read_text()]
    for p in sorted(work.rglob("*")):
        if not p.is_file() or p.name=="EXAMPLE.md": continue
        rel=p.relative_to(work); b=p.read_bytes()
        try:
            s=b.decode("utf-8")
            if "\x00" in s: raise ValueError
            lim=40000 if p.suffix==".py" else 3000
            parts.append(f"\n----- /work/{rel} -----\n{s[:lim]}"+("\n[truncated]" if len(s)>lim else ""))
        except Exception:
            parts.append(f"\n----- /work/{rel} (binary, {len(b)} bytes, hex) -----\n{b[:600].hex()}"+("..." if len(b)>600 else ""))
    return "".join(parts)
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def valid(recfile,task,cur):
    try:
        r=json.loads(recfile.read_text())
    except Exception:
        return None
    if "dg" in r:
        return r if r["dg"]==cur else None
    return r if recfile.stat().st_mtime>(task/"instruction.md").stat().st_mtime else None
def verify(task,slug,prog,timeout=420):
    cmd=['docker','run','--rm','--network=none','--memory=2g','--pids-limit=256','--cpus=2',
         '-v',f'{task}/tests:/tests:ro','-v',f'{prog}:/usr/local/bin/{slug}:ro','-v',f'{task}/environment/work:/work:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','/tests/verify.py']
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
        return p.returncode==0,(p.stderr.decode(errors="replace")[-1500:] if p.returncode else p.stdout.decode(errors="replace")[-200:])
    except subprocess.TimeoutExpired:
        return False,"verify timeout"
def work(slug,i,cur):
    task=ROOT/a.src/slug
    out=OUT/f"{slug}.{i}.json"
    try:
        t=time.time()
        text=public_text(task)
        if E=="q":
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=text)],"q",int(ctl().get("max_tokens",14000)),1.0,True,top_p=0.95)
        else:
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=text)],"d",24000,0.6,True,budget=6000)
        blocks=re.findall(r"```(?:python|py)?\s*\n(.*?)```",body,flags=re.S)
        code=max(blocks,key=len) if blocks else (body if body.lstrip().startswith("#!") else "")
        rec=dict(slug=slug,i=i,dg=cur,reason=reason,tokens=usage.get("completion_tokens"),secs=round(time.time()-t))
        if len(code)<200:
            rec.update(ok=False,err="no code: "+reason)
        else:
            if not code.startswith("#!"): code="#!/usr/bin/env python3\n"+code
            pf=PROG/f"{slug}.{i}.{cur}.py"; pf.write_text(code); pf.chmod(0o755)
            ok,msg=verify(task,slug,pf)
            rec.update(ok=ok,err=msg[-1200:],prog=str(pf))
        out.write_text(json.dumps(rec))
        print(time.strftime("%H:%M:%S"),E,slug,i,"PASS" if rec["ok"] else "FAIL",rec.get("tokens"),rec["secs"],(rec["err"] or "").strip().splitlines()[-1][:150] if not rec["ok"] and rec["err"] else "",flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"XERR",slug,type(e).__name__,str(e)[:200],flush=True)
inflight={}
def ctl():
    try: return json.loads(CTL.read_text())
    except Exception: return {"n":1,"gate":False}
def slug_recs(engine,slug):
    return [f for f in (ROOT/"xs"/engine).glob(f"{slug}.*.json") if re.fullmatch(re.escape(slug)+r"\.\d+\.json",f.name)]
with F.ThreadPoolExecutor(max_workers=400) as pool:
    while True:
        c=ctl()
        if c.get("stop"): break
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        free=c.get("j",a.j)-len(inflight)
        if not c.get("pause") and free>0:
            names=sorted(p.name for p in (ROOT/a.src).iterdir() if p.is_dir() and not p.name.startswith("."))
            todo=[]
            for slug in names:
                task=ROOT/a.src/slug
                if not (task/"instruction.md").exists() or not (task/"tests"/"verify.py").exists(): continue
                if (ROOT/"progress"/f"{slug}.qpass").exists(): continue      # Qwen already solved it one-shot: easy and sufficiently specified
                try: cur=dg(task)
                except Exception: continue
                n=c.get("n",1)
                wf=ROOT/"ctl"/f"want_{E}"/slug
                if wf.exists():
                    try: n=max(n,int(wf.read_text().strip()))
                    except Exception: pass
                prio=1
                if E=="q":
                    dpass=False
                    for f in slug_recs("d",slug):
                        r=valid(f,task,cur)
                        if r and r.get("ok"): dpass=True
                    final=(ROOT/"progress"/f"{slug}.final").exists()
                    if c.get("gate") and not (dpass or final): continue
                    try: nl=(task/"solution"/"solve.sh").read_text().count("\n")
                    except Exception: nl=0
                    if nl<c.get("minlines",0): continue
                    prio=0 if dpass else 1 if final else 2
                else:
                    if c.get("need_audit") and not (ROOT/"progress"/f"{slug}.audit").exists(): continue
                    # skip blind solving when Qwen has already passed this version
                    if any((valid(f,task,cur) or {}).get("ok") for f in slug_recs("q",slug)): continue
                for i in range(n):
                    key=(slug,i,cur)
                    if key in inflight: continue
                    f=OUT/f"{slug}.{i}.json"
                    if f.exists():
                        if E=="q":
                            # one-shot difficulty probe runs once per task (any ticket version); a pass is sticky
                            try:
                                if json.loads(f.read_text()).get("ok"): (ROOT/"progress"/f"{slug}.qpass").write_text(cur)
                            except Exception: pass
                            continue
                        r=valid(f,task,cur)
                        if r: continue
                        try: shutil.move(str(f),str(OLD/f"{E}.{slug}.{i}.{int(time.time())}.json"))
                        except Exception: pass
                    todo.append((prio,i,slug,cur))
            todo.sort()
            for prio,i,slug,cur in todo[:free]:
                inflight[(slug,i,cur)]=pool.submit(work,slug,i,cur)
        time.sleep(6)
