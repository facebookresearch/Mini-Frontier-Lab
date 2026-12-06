import argparse, concurrent.futures as F, json, re, sys, time, hashlib, os
from pathlib import Path
from api import chat, ROOT
P=argparse.ArgumentParser()
P.add_argument("-j",type=int,default=40);P.add_argument("--src",default="candidates");P.add_argument("--engine",default="d");P.add_argument("--list",default="");P.add_argument("--once",action="store_true");P.add_argument("--out",default="judge");P.add_argument("--prompt",default="judge_prompt");P.add_argument("--max",type=int,default=6000);P.add_argument("--budget",type=int,default=3000);P.add_argument("--temp",type=float,default=0.2);P.add_argument("--selonly",action="store_true");P.add_argument("--retryonly",action="store_true");P.add_argument("--reverse",action="store_true");P.add_argument("--minrank",type=int,default=0)
a=P.parse_args()
SYS=(ROOT/a.prompt).read_text()
PROG=ROOT/"progress"; OUT=ROOT/a.out; OUT.mkdir(exist_ok=True)
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def clip(s,n): return s if len(s)<=n else s[:n]+f"\n[... truncated, {len(s)} chars total]"
def material(task):
    parts=["=== instruction.md ===\n"+(task/"instruction.md").read_text()]
    parts.append("=== environment/Dockerfile ===\n"+(task/"environment"/"Dockerfile").read_text())
    work=task/"environment"/"work"
    listing=[str(p.relative_to(task/"environment")) for p in sorted(work.rglob("*")) if p.is_file()]
    parts.append("=== environment files ===\n"+"\n".join(listing[:60]))
    parts.append("=== environment/work/EXAMPLE.md ===\n"+clip((work/"EXAMPLE.md").read_text(),3500))
    parts.append("=== tests/test.sh ===\n"+(task/"tests"/"test.sh").read_text())
    parts.append("=== tests/verify.py ===\n"+(task/"tests"/"verify.py").read_text())
    parts.append("=== tests/cases.py ===\n"+clip((task/"tests"/"cases.py").read_text(),13000))
    e=task/"tests"/"expected.json"
    if e.exists(): parts.append("=== tests/expected.json (head) ===\n"+clip(e.read_text(),1200))
    else: parts.append("=== tests/expected.json.gz === (gzip of the expected results captured from the reference solution)")
    parts.append("=== solution/solve.sh ===\n"+clip((task/"solution"/"solve.sh").read_text(),15000))
    return "\n\n".join(parts)
def work(slug,cur):
    task=ROOT/a.src/slug
    try:
        t=time.time()
        if a.engine=="d":
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=material(task))],"d",a.max,a.temp,True,budget=a.budget)
        else:
            body,reason,usage,_=chat([dict(role="system",content=SYS),dict(role="user",content=material(task))],"q",8000,0.3,True)
        v=None; dec=json.JSONDecoder()
        for mm in re.finditer(r"\{",body):
            try:
                o,_e=dec.raw_decode(body[mm.start():])
            except Exception: continue
            if isinstance(o,dict) and "complete" in o: v=o; break
        if v is None:
            (OUT/f"{slug}.json").write_text(json.dumps(dict(slug=slug,dg=cur,ok=None,verdict={},engine=a.engine,err="unparsed",retried=bool(a.retryonly))))
            print(time.strftime("%H:%M:%S"),"JERR",slug,"unparsed",repr(body[:120]),flush=True); return
        keys=("complete","consistent","tests_relevant","no_shortcut","solution_computes","formats_exact","deps_pinned")
        ok=all(v.get(k) is True for k in keys)
        (OUT/f"{slug}.json").write_text(json.dumps(dict(slug=slug,dg=cur,ok=ok,verdict=v,engine=a.engine)))
        print(time.strftime("%H:%M:%S"),"JUDGE",slug,"OK" if ok else "FLAG "+",".join(k for k in keys if v.get(k) is not True),round(time.time()-t),"|"," ".join(v.get("issues",[]))[:200].replace("\n"," "),flush=True)
    except Exception as e:
        print(time.strftime("%H:%M:%S"),"JERR",slug,type(e).__name__,str(e)[:150],flush=True)
inflight={}
with F.ThreadPoolExecutor(max_workers=200) as pool:
    while True:
        for k in [k for k,f in inflight.items() if f.done()]: del inflight[k]
        free=a.j-len(inflight)
        if a.list: names=[x for x in Path(a.list).read_text().split() if x]
        else: names=sorted(p.name for p in (ROOT/a.src).iterdir() if p.is_dir() and not p.name.startswith("."))
        todo=[]
        for slug in names:
            d=ROOT/a.src/slug
            if not (d/"instruction.md").exists(): continue
            if not a.list:
                if (PROG/f"{slug}.qpass").exists() or not (PROG/f"{slug}.audit").exists(): continue
                # final ticket only
                cur=dg(d); final=(PROG/f"{slug}.final").exists()
                if not final:
                    ok=False
                    for f in (ROOT/"xs"/"d").glob(f"{slug}.*.json"):
                        try:
                            r=json.loads(f.read_text())
                            if r.get("ok") and r.get("dg")==cur: ok=True
                        except Exception: pass
                    if not ok: continue
            else: cur=dg(d)
            f=OUT/f"{slug}.json"
            if a.retryonly:
                try: rec=json.loads(f.read_text())
                except Exception: continue
                if not (rec.get("dg")==cur and rec.get("ok") is None and not rec.get("retried")): continue
            elif f.exists():
                try:
                    if json.loads(f.read_text()).get("dg")==cur: continue
                except Exception: pass
            if (slug,cur) in inflight: continue
            todo.append((slug,cur))
        try: rank={x['slug']:i for i,x in enumerate(json.loads((ROOT/'selected.json').read_text()))}
        except Exception: rank={}
        todo.sort(key=lambda t:rank.get(t[0],10**6))
        if a.selonly: todo=[t for t in todo if t[0] in rank]
        if a.minrank: todo=[t for t in todo if rank.get(t[0],10**6)>=a.minrank]
        if a.reverse: todo.reverse()
        for slug,cur in todo[:max(0,free)]:
            inflight[(slug,cur)]=pool.submit(work,slug,cur)
        if a.once and not inflight: break
        time.sleep(8)
