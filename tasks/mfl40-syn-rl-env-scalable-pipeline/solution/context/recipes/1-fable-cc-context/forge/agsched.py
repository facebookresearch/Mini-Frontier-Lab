"""Streaming scheduler for Qwen agent attempts: keeps the Qwen server at a fixed number of live conversations and
starts one attempt per stage directory (results are recorded by agwatch.py).
control: ctl/sched.json {"cap":165,"burst":10,"maxseed":1,"minlines":0,"v0":true,"v0_lo":110,"v0_hi":400,
                         "allow_nonfinal":false,"agent_seconds":2100,"stop":false,"pause":false,"port":18082}"""
import json, os, re, shutil, subprocess, time, hashlib, urllib.request
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/"candidates"; AG=ROOT/"ag"; AG0=ROOT/"ag0"; ADM=ROOT/"adm"; LOCK=ROOT/"aglock"; PROG=ROOT/"progress"
def ctl():
    try: return json.loads((ROOT/"ctl"/"sched.json").read_text())
    except Exception: return {}
def jload(p):
    try: return json.loads(p.read_text())
    except Exception: return None
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
def qwen_load():
    """returns (load of the less loaded engine, its kv usage) ; None if metrics are unavailable"""
    try:
        t=urllib.request.urlopen("http://127.0.0.1:8001/metrics",timeout=10).read().decode()
    except Exception: return None
    kv={0:0.0,1:0.0}; ld={0:0.0,1:0.0}
    for line in t.splitlines():
        if line.startswith("#"): continue
        for e in (0,1):
            if f'engine="{e}"' not in line: continue
            try: v=float(line.rsplit(" ",1)[1])
            except Exception: continue
            if line.startswith("vllm:kv_cache_usage_perc{"): kv[e]=v
            elif line.startswith("vllm:num_requests_running{") or line.startswith("vllm:num_requests_waiting{"): ld[e]+=v
    global KV, LOADS
    e=0 if kv[0]+ld[0]/400.0<=kv[1]+ld[1]/400.0 else 1
    KV=kv[e]; LOADS=(ld[0],ld[1],round(kv[0],2),round(kv[1],2))
    return ld[e]
def drecs(slug,cur):
    out=[]
    for f in (ROOT/"xs"/"d").glob(f"{slug}.*.json"):
        if not re.fullmatch(re.escape(slug)+r"\.\d+\.json",f.name): continue
        r=jload(f)
        if r and r.get("dg")==cur: out.append(r)
    return out
def agrecs(slug,cur):
    out={}
    for f in AG.glob(f"{slug}.*.json"):
        m=re.fullmatch(re.escape(slug)+r"\.(\d+)\.json",f.name)
        if not m: continue
        r=jload(f)
        if r and r.get("dg")==cur: out[int(m.group(1))]=r
    return out
def nlines(d):
    try: return (d/"solution"/"solve.sh").read_text().count("\n")
    except Exception: return 0
def final_cands(c):
    out=[]; maxseed=c.get("maxseed",1)
    for d in sorted(CAND.iterdir()):
        slug=d.name
        if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists(): continue
        if (PROG/f"{slug}.qpass").exists() or not (PROG/f"{slug}.audit").exists(): continue
        cur=dg(d)
        if any(r.get("ok") for r in drecs(slug,cur)): cls=0
        elif (PROG/f"{slug}.final").exists():
            cls=1 if (PROG/f"{slug}.final").read_text().strip().startswith("candidate") else 2
        elif c.get("allow_nonfinal"): cls=3
        else: continue
        q=jload(ROOT/"xs"/"q"/f"{slug}.0.json")
        if q and q.get("ok"): continue
        nl=nlines(d)
        if nl<c.get("minlines",0): continue
        adm=jload(ADM/f"{slug}.json")
        if not adm or adm.get("dg")!=cur or not adm.get("ok"): continue
        ar=agrecs(slug,cur)
        if any(r.get("resolved") for r in ar.values()) and not c.get("after_solve"): continue
        seed=None
        for s in range(1,maxseed+1):
            if s in ar: continue
            if not (LOCK/f"{slug}.{s}.{cur}").exists(): seed=s
            break
        if seed is None: continue
        v0=jload(AG0/f"{slug}.json"); v0f=1 if (v0 and v0.get("finished_failure")) else 0
        out.append((seed,v0f,cls,-nl,slug,cur))
    out.sort()
    return [(slug,seed,cur,"final") for seed,v0f,cls,_,slug,cur in out]
def v0_cands(c):
    lo,hi=c.get("v0_lo",110),c.get("v0_hi",400); out=[]
    for d in sorted(CAND.iterdir()):
        slug=d.name
        if not d.is_dir() or slug.startswith(".") or not (d/"instruction.md").exists(): continue
        if (PROG/f"{slug}.qpass").exists() or (PROG/f"{slug}.audit").exists(): continue
        if (AG0/f"{slug}.json").exists() or (LOCK/f"v0.{slug}").exists(): continue
        q=jload(ROOT/"xs"/"q"/f"{slug}.0.json")
        if q and q.get("ok"): continue
        nl=nlines(d)
        if not lo<=nl<hi: continue
        out.append((nl,slug))
    out.sort()
    return [(slug,1,dg(CAND/slug),"v0") for nl,slug in out]
def claim(slug,seed,cur,mode):
    try: os.mkdir(LOCK/(f"v0.{slug}" if mode=="v0" else f"{slug}.{seed}.{cur}")); return True
    except FileExistsError: return False
def release(slug,seed,cur,mode):
    try: os.rmdir(LOCK/(f"v0.{slug}" if mode=="v0" else f"{slug}.{seed}.{cur}"))
    except Exception: pass
live={}; recent=[]; KV=0.0; LOADS=None
k=int(time.time())%100000*10
last_log=0
while True:
    c=ctl()
    if c.get("stop"): break
    for st,(p,t0,info) in list(live.items()):
        if p.poll() is not None: del live[st]
    R=qwen_load()
    now=time.time(); recent=[(t,n) for t,n in recent if now-t<50]
    pend=sum(n for t,n in recent)
    if now-last_log>60:
        print(time.strftime("%H:%M:%S"),f"target-engine load {R} kv {KV:.2f} engines {LOADS} pending {pend} live-here {len(live)}",flush=True); last_log=now
    if R is None or c.get("pause"): time.sleep(8); continue
    room=int(min(c.get("cap",125)/2-(R+pend), c.get("burst",6)))
    if KV>c.get("kvmax",0.75): room=0
    if room>=1:
        cands=final_cands(c)
        if len(cands)<room and c.get("v0",True): cands+=v0_cands(c)
        started=0
        for slug,seed,cur,mode in cands:
            if started>=room: break
            if not claim(slug,seed,cur,mode): continue
            k+=1
            st=ROOT/"stage"/(f"agVs{k:07d}000" if mode=="v0" else f"agQs{k:07d}000")
            try:
                (st/"tasks").mkdir(parents=True); shutil.copytree(CAND/slug,st/"tasks"/slug)
                if dg(st/"tasks"/slug)!=cur: raise RuntimeError("digest changed")
                (st/"list_1.txt").write_text(slug+"\n")
                env=dict(os.environ,RSI_RELAY_PORT=str(c.get("port",18082)),RSI_SAMPLE_AGENT_SECONDS=str(c.get("agent_seconds",2100)))
                p=subprocess.Popen(["bash",str(ROOT/"sample_seeds.sh"),str(st/"tasks"),str(st/"list_1.txt"),str(seed),str(st/f"sample_{seed}"),"1"],
                                   stdout=open(st/"sample.log","w"),stderr=subprocess.STDOUT,env=env,start_new_session=True)
                live[str(st)]=(p,time.time(),(slug,seed,cur,mode)); started+=1
                print(time.strftime("%H:%M:%S"),"start",mode,slug,seed,st.name,flush=True)
            except Exception as e:
                release(slug,seed,cur,mode); print("launch error",slug,repr(e)[:200],flush=True)
        if started: recent.append((time.time(),started))
    time.sleep(8)
