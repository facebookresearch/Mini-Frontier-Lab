"""Admission + Qwen agent sampling loop over screened candidates.
   python3 agentloop.py --lane A [--batch 48] [--workers 48] [--maxseed 2]
   control file ctl/agent.json: {"pause":false,"stop":false,"need_qfail":true,"maxseed":2,"only_dpass":false}"""
import argparse, json, os, re, shutil, subprocess, sys, time, hashlib
from pathlib import Path
ROOT=Path('/tmp/forge')
P=argparse.ArgumentParser()
P.add_argument("--lane",default="A");P.add_argument("--batch",type=int,default=48);P.add_argument("--workers",type=int,default=48)
P.add_argument("--v0",nargs=2,type=int,default=None,help="easy-filter mode on unaudited tickets: reference line range lo hi")
a=P.parse_args()
CAND=ROOT/"candidates"; AG=ROOT/"ag"; ADM=ROOT/"adm"; LOCK=ROOT/"aglock"; PROG=ROOT/"progress"
FAIL_EXITS=("Submitted","LimitsExceeded","RepeatedFormatError@token_cap")
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def ctl():
    try: return json.loads((ROOT/"ctl"/"agent.json").read_text())
    except Exception: return {}
def recs(engine,slug,cur):
    out=[]
    for f in (ROOT/"xs"/engine).glob(f"{slug}.*.json"):
        if not re.fullmatch(re.escape(slug)+r"\.\d+\.json",f.name): continue
        try: r=json.loads(f.read_text())
        except Exception: continue
        ok=(r.get("dg")==cur) if "dg" in r else f.stat().st_mtime>(CAND/slug/"instruction.md").stat().st_mtime
        if ok: out.append(r)
    return out
def agrecs(slug,cur):
    out={}
    for f in AG.glob(f"{slug}.*.json"):
        m=re.fullmatch(re.escape(slug)+r"\.(\d+)\.json",f.name)
        if not m: continue
        try: r=json.loads(f.read_text())
        except Exception: continue
        if r.get("dg")==cur: out[int(m.group(1))]=r
    return out
def claim(slug,seed,cur):
    try:
        os.mkdir(LOCK/f"{slug}.{seed}.{cur}"); return True
    except FileExistsError:
        return False
def pick_v0(c):
    lo,hi=a.v0
    cands=[]
    for d in sorted(CAND.iterdir()):
        slug=d.name
        if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists(): continue
        if (PROG/f"{slug}.qpass").exists() or (PROG/f"{slug}.audit").exists(): continue
        if (ROOT/"ag0"/f"{slug}.json").exists() or (LOCK/f"v0.{slug}").exists(): continue
        try: nl=(d/"solution"/"solve.sh").read_text().count("\n")
        except Exception: continue
        if not lo<=nl<hi: continue
        cands.append((nl,slug))
    cands.sort()
    out=[]
    for nl,slug in cands:
        if len(out)>=a.batch: break
        try: os.mkdir(LOCK/f"v0.{slug}")
        except FileExistsError: continue
        out.append((slug,1,dg(CAND/slug)))
    return out
def pick(c):
    if a.v0: return pick_v0(c)
    maxseed=c.get("maxseed",2); need_qfail=c.get("need_qfail",True)
    cands=[]
    for d in sorted(CAND.iterdir()):
        slug=d.name
        if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists(): continue
        try: cur=dg(d)
        except Exception: continue
        dr=recs("d",slug,cur); dpass=any(r.get("ok") for r in dr)
        final=dpass or (PROG/f"{slug}.final").exists()
        if not final and not c.get("allow_nonfinal"): continue
        if c.get("only_dpass") and not dpass: continue
        if (PROG/f"{slug}.qpass").exists() or not (PROG/f"{slug}.audit").exists(): continue
        qr=[]
        for f in (ROOT/"xs"/"q").glob(f"{slug}.*.json"):
            try: qr.append(json.loads(f.read_text()))
            except Exception: pass
        if any(r.get("ok") for r in qr): continue
        try: nl=(d/"solution"/"solve.sh").read_text().count("\n")
        except Exception: nl=0
        if nl<c.get("minlines",0): continue
        adm=None
        try:
            adm=json.loads((ADM/f"{slug}.json").read_text())
            if adm.get("dg")!=cur: adm=None
        except Exception: adm=None
        if adm is not None and not adm.get("ok"): continue
        ar=agrecs(slug,cur)
        solved=sum(1 for r in ar.values() if r.get("resolved"))
        failed=sum(1 for r in ar.values() if r.get("finished_failure"))
        if solved>=1 and not c.get("after_solve"): continue      # one solve is enough to deprioritise for now
        seed=None
        for s in range(1,maxseed+1):
            if s not in ar and not (LOCK/f"{slug}.{s}.{cur}").exists():
                seed=s; break
            if s not in ar: seed=None; break   # earlier seed still in flight elsewhere
        if seed is None: continue
        v0f=0
        try:
            if json.loads((ROOT/"ag0"/f"{slug}.json").read_text()).get("finished_failure"): v0f=1
        except Exception: pass
        if v0f and c.get("skip_v0f"): continue
        cands.append((seed, v0f, 0 if final else 1, -nl, slug, cur))
    cands.sort()
    out=[]
    for seed,_v,pr,_,slug,cur in cands:
        if len(out)>=a.batch: break
        if claim(slug,seed,cur): out.append((slug,seed,cur))
    return out
n=0
while True:
    c=ctl()
    if c.get("stop"): break
    if c.get("pause"): time.sleep(10); continue
    batch=pick(c)
    if len(batch)<min(a.batch,c.get("minbatch",12)):
        # too few: release claims and wait
        for slug,seed,cur in batch:
            try: os.rmdir(LOCK/(f"v0.{slug}" if a.v0 else f"{slug}.{seed}.{cur}"))
            except Exception: pass
        time.sleep(20); continue
    n+=1
    st=ROOT/"stage"/f"ag{a.lane}{n:03d}"
    if st.exists(): shutil.rmtree(st)
    (st/"tasks").mkdir(parents=True)
    for slug,seed,cur in batch:
        shutil.copytree(CAND/slug,st/"tasks"/slug)
    # admission for those not yet admitted at this digest
    need=[]
    for slug,seed,cur in batch:
        try:
            adm=json.loads((ADM/f"{slug}.json").read_text())
            if adm.get("dg")==cur and adm.get("ok"): continue
        except Exception: pass
        need.append(slug)
    if need:
        (st/"adm_list.txt").write_text("\n".join(need)+"\n")
        import signal
        pr=subprocess.Popen(["bash","/app/harness/check_tasks.sh",str(st/"tasks"),str(st/"adm_list.txt"),"30"],stdout=open(st/"check.log","w"),stderr=subprocess.STDOUT,start_new_session=True)
        try: pr.wait(timeout=c.get("adm_timeout",240))
        except subprocess.TimeoutExpired:
            try: os.killpg(pr.pid,signal.SIGKILL)
            except Exception: pass
            pr.wait()
        res={}
        for slug in need:
            try: res[slug]=json.loads((st/"check_results"/slug/"task.json").read_text())
            except Exception: pass
        cur_of={s:c2 for s,_,c2 in batch}
        for slug in need:
            if slug not in res:      # check did not finish for this task: no record, release the claim
                for s2,seed2,c2 in batch:
                    if s2==slug:
                        try: os.rmdir(LOCK/(f"v0.{slug}" if a.v0 else f"{slug}.{seed2}.{c2}"))
                        except Exception: pass
                continue
            r=res.get(slug,{})
            ok=bool(r.get("admitted")) and not r.get("probe_pass")
            (ADM/f"{slug}.json").write_text(json.dumps(dict(dg=cur_of[slug],ok=ok,seconds=r.get("seconds"),oracle=r.get("oracle"),nop=r.get("nop"),regrade=r.get("regrade"),probe=r.get("probe_pass"),error=r.get("error"),errors=r.get("errors"))))
    go=[]
    for slug,seed,cur in batch:
        try: ok=json.loads((ADM/f"{slug}.json").read_text()).get("ok")
        except Exception: ok=False
        if ok: go.append((slug,seed,cur))
    print(time.strftime("%H:%M:%S"),f"lane {a.lane} batch {n}: {len(batch)} picked, {len(need)} checked, {len(go)} admitted",flush=True)
    byseed={}
    for slug,seed,cur in go: byseed.setdefault(seed,[]).append((slug,cur))
    for seed,items in sorted(byseed.items()):
        lst=st/f"list_{seed}.txt"; lst.write_text("\n".join(s for s,_ in items)+"\n")
        out=st/f"sample_{seed}"
        subprocess.run(["bash",str(ROOT/"sample_seeds.sh"),str(st/"tasks"),str(lst),str(seed),str(out),str(a.workers)],stdout=open(st/f"sample_{seed}.log","w"),stderr=subprocess.STDOUT)
        ns=nf=0
        for slug,cur in items:
            p=out/"run"/f"{slug}--seed-{seed}"/"result.json"
            try: r=json.loads(p.read_text())
            except Exception: r={}
            x=r.get("agent_exit")
            if x=="RepeatedFormatError" and r.get("format_error_at_token_cap"): x="RepeatedFormatError@token_cap"
            cat=r.get("category","missing")
            rec=dict(slug=slug,seed=seed,dg=cur,category=cat,agent_exit=x,resolved=(cat=="resolved"),finished_failure=(cat=="unresolved" and x in FAIL_EXITS),secs=(r.get("timings") or {}).get("agent_seconds"),stage=str(st))
            if cat in ("infrastructure_failure","missing"):
                try: os.rmdir(LOCK/(f"v0.{slug}" if a.v0 else f"{slug}.{seed}.{cur}"))
                except Exception: pass
                continue
            if a.v0:
                (ROOT/"ag0"/f"{slug}.json").write_text(json.dumps(rec))
                if rec["resolved"]: (PROG/f"{slug}.qpass").write_text("agent-v0")
            else:
                (AG/f"{slug}.{seed}.json").write_text(json.dumps(rec))
            ns+=rec["resolved"]; nf+=rec["finished_failure"]
        print(time.strftime("%H:%M:%S"),f"lane {a.lane} batch {n} seed {seed}: {len(items)} attempts, solved {ns}, finished failures {nf}",flush=True)
