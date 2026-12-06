"""Blind solves with per-case coverage.  For every candidate, N independent one-shot programs are written from the PUBLIC
files only (instruction + /work) by DeepSeek (engine d) or Qwen3.8-27B (engine q); each is run against the task's tests
case by case.  Record cov/<slug>.<engine><i>.json = {idg, tdg, ok, cases:[{name,ok,err}], ...}.
   python3 blind.py --engine d -j 100 --n 3"""
import argparse, concurrent.futures as F, json, re, subprocess, sys, time, hashlib, os
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser()
P.add_argument("--engine",default="d");P.add_argument("-j",type=int,default=80);P.add_argument("--n",type=int,default=3);P.add_argument("--list",default="");P.add_argument("--once",action="store_true")
a=P.parse_args()
E=a.engine; CAND=ROOT/"candidates"; COV=ROOT/"cov"; XP=ROOT/"xprog"/E; XP.mkdir(parents=True,exist_ok=True)
SYS="You are an expert software engineer. Implement the command described in the task as ONE self-contained Python 3.12 program using only the standard library. Follow every rule of the task exactly; the program will be checked black-box against many unseen inputs, including large ones under the stated time limit. Think carefully, then output ONLY the complete program inside a single ```python fenced block, starting with #!/usr/bin/env python3."
def public_text(task):
    parts=[(task/"instruction.md").read_text()]
    work=task/"environment"/"work"
    files=sorted(p for p in work.rglob("*") if p.is_file())
    files.sort(key=lambda p:(p.name!="EXAMPLE.md",p.suffix!=".py",str(p)))
    for p in files:
        rel=p.relative_to(work); b=p.read_bytes()
        try:
            s=b.decode("utf-8")
            if "\x00" in s: raise ValueError
            lim=40000 if p.suffix==".py" else 6000 if p.name=="EXAMPLE.md" else 3000
            parts.append(f"\n\n----- /work/{rel} -----\n{s[:lim]}"+("\n[truncated]" if len(s)>lim else ""))
        except Exception:
            parts.append(f"\n\n----- /work/{rel} (binary, {len(b)} bytes, hex) -----\n{b[:600].hex()}"+("..." if len(b)>600 else ""))
    return "".join(parts)
def idg(task):
    h=hashlib.sha256(); h.update((task/"instruction.md").read_bytes())
    for p in sorted((task/"environment").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def tdg(task):
    h=hashlib.sha256()
    for p in sorted((task/"tests").rglob("*")):
        if p.is_file(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def casecheck(task,slug,prog,timeout=900):
    cmd=['docker','run','--rm','--network=none','--memory=3g','--pids-limit=256','--cpus=2',
         '-v',f'{task}/tests:/tests:ro','-v',f'{prog}:/usr/local/bin/{slug}:ro','-v',f'{task}/environment/work:/work:ro','-v',f'{ROOT}/casecheck.py:/casecheck.py:ro',
         '-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','/casecheck.py']
    try:
        p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=timeout)
    except subprocess.TimeoutExpired:
        return None,"casecheck timeout"
    m=re.search(r"^CASEREPORT (.*)$",p.stdout.decode(errors="replace"),flags=re.M)
    if not m: return None,(p.stderr.decode(errors="replace")[-600:] or "no report")
    return json.loads(m.group(1)),""
def work(slug,i,cur):
    task=CAND/slug; out=COV/f"{slug}.{E}{i}.json"
    try:
        t=time.time(); text=public_text(task)
        if E=="q":
            body,reason,usage,_=chat([dict(role="system",content=SYS+" You have NO tools and no shell in this conversation: never emit tool calls or commands. Every file you may need is printed in full in the message. Reply with the final program only."),dict(role="user",content=text+"\n\n(All public files are shown above. Reply now with the complete program in one ```python block; no tool calls.)")],"q",15000,0.8,False,top_p=0.95)
        else:
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=text)],"d",26000,0.7,True,budget=7000)
        blocks=re.findall(r"```(?:python|py)?\s*\n(.*?)```",body,flags=re.S)
        code=max(blocks,key=len) if blocks else (body if body.lstrip().startswith("#!") else "")
        rec=dict(slug=slug,i=i,idg=cur,tdg=tdg(task),reason=reason,tokens=usage.get("completion_tokens"),secs=round(time.time()-t))
        if len(code)<200:
            rec.update(ok=False,cases=None,err="no code: "+str(reason))
        else:
            if not code.startswith("#!"): code="#!/usr/bin/env python3\n"+code
            pf=XP/f"{slug}.{i}.{cur}.py"; pf.write_text(code); pf.chmod(0o755)
            cases,err=casecheck(task,slug,pf)
            rec.update(ok=bool(cases) and all(c["ok"] for c in cases),cases=cases,err=err,prog=str(pf))
        tmp=out.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
        n=len(rec["cases"] or []); k=sum(1 for c in (rec["cases"] or []) if c["ok"])
        print(time.strftime("%H:%M:%S"),E,slug,i,"PASS" if rec["ok"] else "FAIL",f"{k}/{n}",rec.get("tokens"),rec["secs"],(rec.get("err") or "")[:100].replace("\n"," "),flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"XERR",slug,type(e).__name__,str(e)[:200],flush=True)
def ctl():
    try: return json.loads((ROOT/"ctl"/f"blind_{E}.json").read_text())
    except Exception: return {}
def held(slug,task,cur,c):
    """True while the instruction of a candidate is still being rewritten by the spec loop: blind solves of an
    intermediate text would be wasted.  First texts and final texts are never held."""
    marks=[]
    for f in (ROOT/"progress").glob(f"{slug}.fix*"):
        try: marks.append(json.loads(f.read_text()))
        except Exception: pass
    if not any(m.get("changed") for m in marks): return False
    ct=tdg(task); recs=[]
    for f in sorted((ROOT/"judge").glob(f"{slug}.*.json")):
        try: r=json.loads(f.read_text())
        except Exception: continue
        if r.get("idg")==cur and r.get("tdg")==ct and r.get("ok") is not None: recs.append((r.get("round",0),r))
    until=c.get("fix_until",0)
    if not recs: return time.time()<until+600
    recs.sort(key=lambda x:x[0])
    if recs[-1][1]["ok"]: return False
    if len(marks)>=c.get("rounds",2) or time.time()>until: return False
    return True
inflight={}
with F.ThreadPoolExecutor(max_workers=400) as pool:
    while True:
        c=ctl()
        if c.get("stop"): break
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        free=c.get("j",a.j)-len(inflight); n=c.get("n",a.n)
        if a.list: names=[x for x in Path(a.list).read_text().split() if x]
        else: names=sorted(p.name for p in CAND.iterdir() if p.is_dir() and not p.name.startswith("."))
        todo=[]
        for slug in names:
            task=CAND/slug
            if not (task/"instruction.md").exists() or not (task/"tests"/"verify.py").exists(): continue
            if (ROOT/"progress"/f"{slug}.drop").exists(): continue
            try: cur=idg(task)
            except Exception: continue
            try:
                if held(slug,task,cur,c): continue
            except Exception: pass
            have=0
            for i in range(n):
                f=COV/f"{slug}.{E}{i}.json"
                if (slug,i) in inflight: have+=1; continue
                if f.exists():
                    try:
                        if json.loads(f.read_text()).get("idg")==cur: have+=1; continue
                    except Exception: pass
                todo.append((have,i,slug,cur))
        todo.sort()
        for have,i,slug,cur in todo[:max(0,free)]:
            inflight[(slug,i)]=pool.submit(work,slug,i,cur)
        if a.once and not inflight: break
        time.sleep(5)
