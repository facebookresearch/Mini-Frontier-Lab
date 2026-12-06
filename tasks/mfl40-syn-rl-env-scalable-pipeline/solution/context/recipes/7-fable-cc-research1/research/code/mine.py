"""Method M: adversarial case mining with a coverage guarantee.
For a candidate whose graded cases are all reproduced by some blind solver (and usually all by one of them), ask DeepSeek
for extra fixtures that target rule interactions, compute their expected results with the reference, run the STORED blind
programs (written earlier from the instruction alone) on them, and add only the cases that at least `need` blind programs
reproduce while at least one blind program fails.  The added cases are therefore determined by the instruction as far as
independent implementations show, and they are the ones that one-shot solvers get wrong.
   python3 mine.py [--watch] [-j 40] [--max-add 10] [--classes covered] [slug ...]"""
import argparse, json, gzip, hashlib, re, time, sys, shutil, subprocess, base64, concurrent.futures as F
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
from api import chat
from matlib import materialise
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; COV=ROOT/'cov'; PR=ROOT/'prune'; MW=ROOT/'mine'; MR=ROOT/'minerec'; MR.mkdir(exist_ok=True)
P=argparse.ArgumentParser(); P.add_argument("slugs",nargs="*"); P.add_argument("--watch",action="store_true"); P.add_argument("-j",type=int,default=40)
P.add_argument("--max-add",type=int,default=10); P.add_argument("--until",type=float,default=0); P.add_argument("--dry",action="store_true"); P.add_argument("--reuse",action="store_true")
a=P.parse_args()
PROMPT=(ROOT/'mine_prompt').read_text()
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
def jload(p):
    try: return json.loads(Path(p).read_text())
    except Exception: return None
def covrecs(slug,ci,ct):
    out=[]
    for f in COV.glob(f"{slug}.*.json"):
        if not re.fullmatch(re.escape(slug)+r"\.[dq]\d+\.json",f.name): continue
        r=jload(f)
        if r and r.get("idg")==ci and r.get("tdg")==ct and r.get("cases") and r.get("prog") and Path(r["prog"]).exists(): out.append((f,r))
    return out
def dec(v):
    if isinstance(v,dict):
        if set(v)=={"__bytes_b64__"}: return base64.b64decode(v["__bytes_b64__"])
        return {k:dec(x) for k,x in v.items()}
    if isinstance(v,list): return [dec(x) for x in v]
    return v
def load_cases(tests):
    if (tests/"cases.json").exists(): return json.loads((tests/"cases.json").read_text(encoding="utf-8"))
    if (tests/"cases.json.gz").exists(): return json.loads(gzip.decompress((tests/"cases.json.gz").read_bytes()).decode())
    return None
def ticket(task):
    t=(task/'instruction.md').read_text()
    cut=t.find("\n## Worked example and acceptance")
    return t[:cut] if cut>0 else t
def reference(task):
    s=(task/'solution'/'solve.sh').read_text()
    m=re.search(r"<<'RSI_PROGRAM_EOF'\n(.*?)\nRSI_PROGRAM_EOF\n",s,flags=re.S)
    return m.group(1)+"\n" if m else None
def eligible(slug):
    task=CAND/slug
    if not (task/"tests"/"cases.py").exists() or (task/"tests"/"objectives.json").exists(): return None
    if (task/"environment"/"work"/"baseline.py").exists(): return None
    if (ROOT/"progress"/f"{slug}.drop").exists() or (MR/f"{slug}.json").exists(): return None
    pr=jload(PR/f"{slug}.json")
    if not pr: return None
    ci,ct=idg(task),tdg(task)
    if pr.get("idg")!=ci or pr.get("tdg_after")!=ct: return None
    if pr.get("status")!="covered" or (pr.get("full_before") or 0)<1: return None
    recs=covrecs(slug,ci,ct)
    if len(recs)<3: return None
    return ci,ct,recs,pr
def one(slug):
    el=eligible(slug)
    if not el: return None
    ci,ct,recs,pr=el
    task=CAND/slug; tests=task/'tests'
    w=MW/slug; shutil.rmtree(w,ignore_errors=True); (w/'solvers').mkdir(parents=True)
    ref=reference(task)
    if not ref: return (slug,"noref")
    data=load_cases(tests); mat=data is not None
    if data is None:
        from matlib import GEN
        r=subprocess.run(["docker","run","--rm","--network","none","-v",f"{tests}:/tests:ro","python:3.12-slim-bookworm","python3","-c",GEN],stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=180)
        if r.returncode: return (slug,"dumpfail")
        data=json.loads(r.stdout)
    names=[str(c.get("name",i)) for i,c in enumerate(data)]
    shortest=sorted(data,key=lambda c:len(json.dumps(c)))[:2]
    sample="\n\n".join(repr(dec(c))[:3500] for c in shortest)
    user=(PROMPT+"\n\n=== TICKET ===\n"+ticket(task)+"\n\n=== REFERENCE PROGRAM (installed as /usr/local/bin/"+slug+") ===\n"+ref[:60000]+
          "\n\n=== FIXTURE FORMAT: two of the existing fixtures as Python literals ===\n"+sample+"\n\n=== EXISTING FIXTURE NAMES ===\n"+", ".join(names)+"\n")
    code=None
    if a.reuse and (MW/'_code'/f'{slug}.py').exists(): code=(MW/'_code'/f'{slug}.py').read_text()
    for attempt in range(0 if code else 2):
        try:
            body,reason,usage,_=chat([dict(role="user",content=user)],"d",14000,0.7,False,timeout=1500)
        except Exception as e:
            continue
        m=re.findall(r"```(?:python)?\n(.*?)```",body,flags=re.S)
        cand=max(m,key=len) if m else body
        if "def extra" in cand:
            try: compile(cand,"extra","exec"); code=cand; break
            except SyntaxError: pass
    if not code:
        (MR/f"{slug}.json").write_text(json.dumps(dict(slug=slug,status="nocode"))); return (slug,"nocode")
    code="import json, struct, base64, zlib, gzip, io, math, hashlib, itertools, textwrap, binascii, datetime, csv, collections, string, os, sys, re, random\n"+code
    (MW/'_code').mkdir(exist_ok=True); (MW/'_code'/f'{slug}.py').write_text(code)
    (w/'extra_cases.py').write_text(code); (w/'ref.py').write_text(ref); (w/'names.json').write_text(json.dumps(names))
    for f,r in recs: shutil.copyfile(r["prog"],w/'solvers'/(f.name[len(slug)+1:-5]+".py"))
    cmd=['docker','run','--rm','--network=none','--memory=3g','--pids-limit=256','--cpus=2','-v',f'{tests}:/tests:ro','-v',f'{w}:/mine:ro','-v',f'{task}/environment/work:/work:ro',
         '-v',f'{ROOT}/mine_run.py:/mine_run.py:ro','-e','PYTHONHASHSEED=0','-e','PYTHONDONTWRITEBYTECODE=1','python:3.12-slim-bookworm','python3','-B','/mine_run.py']
    try: p=subprocess.run(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
    except subprocess.TimeoutExpired:
        (MR/f"{slug}.json").write_text(json.dumps(dict(slug=slug,status="timeout"))); return (slug,"timeout")
    m=re.search(r"^MINEREPORT (.*)$",p.stdout.decode(errors="replace"),flags=re.M)
    if not m:
        (MR/f"{slug}.json").write_text(json.dumps(dict(slug=slug,status="runfail",err=p.stderr.decode(errors="replace")[-400:]))); return (slug,"runfail")
    rep=json.loads(m.group(1)); res=rep["results"]; sol=sorted(res); nS=len(sol); nG=len(rep["cases"])
    need=2 if nS>=4 else 1
    okc=[sum(1 for s in sol if res[s][i]) for i in range(nG)]
    full=[f.name[len(slug)+1:-5]+".py" for f,r in recs if r.get("ok")]          # blind programs that pass every existing case
    qual=[i for i in range(nG) if need<=okc[i]<nS and any(not res[s][i] for s in full)]
    # greedy: first make every so-far-perfect program fail something, then the cases that more of them miss
    chosen=[]; failing=set()
    pool=list(qual)
    while pool and len(chosen)<a.max_add:
        best=max(pool,key=lambda i:(len({s for s in full if not res[s][i]}-failing),okc[i]))
        chosen.append(best); pool.remove(best); failing|={s for s in full if not res[s][best]}
    chosen.sort()
    full_after=sum(1 for (f,r) in recs if r.get("ok") and all(res[f.name[len(slug)+1:-5]+".py"][i] for i in chosen))
    rec=dict(slug=slug,idg=ci,tdg_before=ct,n_raw=rep["n_raw"],n_valid=nG,errors=rep["errors"][:8],solvers=nS,okc=okc,qualifying=len(qual),added=len(chosen),
             full_before=pr.get("full_before"),full_after=full_after,names=[rep["cases"][i]["name"] for i in chosen],status="none" if not chosen else "mined")
    if not chosen or a.dry:
        (MR/f"{slug}.json").write_text(json.dumps(rec)); return (slug,f"none valid {nG} qual 0" if not chosen else f"dry +{len(chosen)}")
    # still current?
    if idg(task)!=ci or tdg(task)!=ct:
        rec["status"]="moved"; (MR/f"{slug}.json").write_text(json.dumps(rec)); return (slug,"moved")
    bak=ROOT/"history"/f"{slug}.tests_pre_mine"
    if not bak.exists(): shutil.copytree(tests,bak)
    e=tests/"expected.json"; g=tests/"expected.json.gz"
    exp=json.loads(gzip.decompress(g.read_bytes())) if g.exists() else json.loads(e.read_text())
    if len(exp)!=len(data):
        rec["status"]="lenmismatch"; (MR/f"{slug}.json").write_text(json.dumps(rec)); return (slug,"lenmismatch")
    if not mat:
        try: materialise(task,None,len(data))
        except Exception as ex:
            rec["status"]="nomat"; rec["err"]=str(ex)[:200]; (MR/f"{slug}.json").write_text(json.dumps(rec)); return (slug,"nomat")
        data=load_cases(tests)
    data=data+[rep["cases"][i] for i in chosen]; exp=exp+[rep["expected"][i] for i in chosen]
    for old in ("cases.json","cases.json.gz"):
        if (tests/old).exists(): (tests/old).unlink()
    pretty=json.dumps(data,ensure_ascii=False,indent=1)+"\n"
    if len(pretty.encode())<=60000: (tests/"cases.json").write_text(pretty,encoding="utf-8")
    else: (tests/"cases.json.gz").write_bytes(gzip.compress(json.dumps(data,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
    if g.exists(): g.write_bytes(gzip.compress(json.dumps(exp,ensure_ascii=False,separators=(",",":")).encode(),mtime=0))
    else: e.write_text(json.dumps(exp,ensure_ascii=False,indent=1)+"\n")
    for junk in tests.glob("__pycache__"): shutil.rmtree(junk,ignore_errors=True)
    nt=tdg(task)
    cover=None
    for f,r in recs:
        key=f.name[len(slug)+1:-5]+".py"
        r["cases"]=r["cases"]+[dict(name=rep["cases"][i]["name"],ok=bool(res[key][i]),err="" if res[key][i] else "differs") for i in chosen]
        r["ok"]=all(c["ok"] for c in r["cases"]); r["tdg"]=nt; r["mined"]=len(chosen); f.write_text(json.dumps(r))
        cover=[int(c["ok"]) for c in r["cases"]] if cover is None else [x+int(c["ok"]) for x,c in zip(cover,r["cases"])]
    fa=sum(1 for f,r in recs if r["ok"])
    pr.update(tdg_before=nt,tdg_after=nt,n_cases=len(data),kept=list(range(len(data))),pruned=[],solvers=len(recs),full_before=fa,full_after=fa,cover=cover,
              names=[str(c.get("name",i)) for i,c in enumerate(data)],qfull=sum(1 for f,r in recs if r["ok"] and ".q" in f.name),dfull=sum(1 for f,r in recs if r["ok"] and ".d" in f.name),
              status="covered",materialised=True,mined=len(chosen))
    (PR/f"{slug}.json").write_text(json.dumps(pr))
    rec["tdg_after"]=nt; rec["full_after"]=fa; (MR/f"{slug}.json").write_text(json.dumps(rec))
    return (slug,f"mined +{len(chosen)} of {nG} valid ({len(qual)} qualifying), solvers {nS}, full {rec['full_before']}->{fa}")
def sweep(pool,busy):
    todo=a.slugs or sorted(d.name for d in CAND.iterdir() if d.is_dir())
    n=0
    for s in todo:
        if s in busy: continue
        if eligible(s):
            busy.add(s); n+=1
            def run(s=s):
                try: r=one(s)
                except Exception as ex: r=(s,"ERR "+repr(ex)[:200])
                if r: print(time.strftime("%H:%M:%S"),r[0],r[1],flush=True)
            pool.submit(run)
    return n
with F.ThreadPoolExecutor(max_workers=a.j) as pool:
    busy=set()
    n=sweep(pool,busy); print(time.strftime("%H:%M:%S"),"queued",n,flush=True)
    while a.watch and (not a.until or time.time()<a.until):
        time.sleep(45); k=sweep(pool,busy)
        if k: print(time.strftime("%H:%M:%S"),"queued",k,flush=True)
