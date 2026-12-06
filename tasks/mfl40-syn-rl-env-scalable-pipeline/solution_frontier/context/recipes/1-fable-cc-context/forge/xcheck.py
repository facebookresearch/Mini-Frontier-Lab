import argparse, concurrent.futures as F, json, re, subprocess, sys, time, traceback, hashlib, os
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser()
P.add_argument("--engine",default="q");P.add_argument("-n",type=int,default=1);P.add_argument("-j",type=int,default=96);P.add_argument("--src",default="candidates")
P.add_argument("--once",action="store_true");P.add_argument("--list",default="");P.add_argument("--think",type=int,default=1)
a=P.parse_args()
OUT=ROOT/"xs"/a.engine; OUT.mkdir(parents=True,exist_ok=True)
PROG=ROOT/"xprog"/a.engine; PROG.mkdir(parents=True,exist_ok=True)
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
def digest(task):
    h=hashlib.sha256()
    for p in sorted(task.rglob("*")):
        if p.is_file(): h.update(str(p.relative_to(task)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
def verify(task,slug,prog,timeout=420):
    cmd=['docker','run','--rm','--network=none','--memory=2g','--pids-limit=256','--cpus=2',
         '-v',f'{task}/tests:/tests:ro','-v',f'{prog}:/usr/local/bin/{slug}:ro','-v',f'{task}/environment/work:/work:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','/tests/verify.py']
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
        return p.returncode==0,(p.stderr.decode(errors="replace")[-1500:] if p.returncode else p.stdout.decode(errors="replace")[-200:])
    except subprocess.TimeoutExpired:
        return False,"verify timeout"
def work(slug,i):
    task=ROOT/a.src/slug
    out=OUT/f"{slug}.{i}.json"
    try:
        d=digest(task)
        t=time.time()
        if a.engine=="q":
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=public_text(task))],"q",30000,1.0,bool(a.think),top_p=0.95)
        else:
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=public_text(task))],"d",24000,0.6,True,budget=6000)
        blocks=re.findall(r"```(?:python|py)?\s*\n(.*?)```",body,flags=re.S)
        code=max(blocks,key=len) if blocks else (body if body.lstrip().startswith("#!") else "")
        rec=dict(slug=slug,i=i,digest=d,reason=reason,tokens=usage.get("completion_tokens"),secs=round(time.time()-t))
        if len(code)<200:
            rec.update(ok=False,err="no code: "+reason)
        else:
            if not code.startswith("#!"): code="#!/usr/bin/env python3\n"+code
            pf=PROG/f"{slug}.{i}.py"; pf.write_text(code); pf.chmod(0o755)
            ok,msg=verify(task,slug,pf)
            rec.update(ok=ok,err=msg[-700:])
        out.write_text(json.dumps(rec))
        print(time.strftime("%H:%M:%S"),a.engine,slug,i,"PASS" if rec["ok"] else "FAIL",rec.get("tokens"),rec["secs"],(rec["err"] or "").strip().splitlines()[-1][:150] if not rec["ok"] and rec["err"] else "",flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"XERR",slug,type(e).__name__,str(e)[:200],flush=True)
inflight={}
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    while True:
        names=[l.strip() for l in Path(a.list).read_text().split()] if a.list else sorted(p.name for p in (ROOT/a.src).iterdir() if p.is_dir() and not p.name.startswith("."))
        for slug in names:
            for i in range(a.n):
                key=(slug,i)
                if key in inflight: continue
                if (OUT/f"{slug}.{i}.json").exists(): continue
                if not (ROOT/a.src/slug/"instruction.md").exists(): continue
                inflight[key]=pool.submit(work,slug,i)
        if a.once and all(f.done() for f in inflight.values()): break
        time.sleep(5)
