"""Run Qwen3.8-27B agent attempts (the grader's harness) on a list of candidates and record ag/<slug>.<seed>.json.
   python3 agrun.py --name r01 --list file --seeds "1 2" [--workers 48]
Records: {slug, seed, dg, category, agent_exit, resolved, finished_failure, secs, run}"""
import argparse, json, os, shutil, subprocess, sys, time, hashlib, signal
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; AG=ROOT/'ag'
P=argparse.ArgumentParser()
P.add_argument("--name",required=True);P.add_argument("--list",required=True);P.add_argument("--seeds",default="1 2");P.add_argument("--workers",type=int,default=48);P.add_argument("--timeout",type=int,default=3000)
a=P.parse_args()
FAIL_EXITS=("Submitted","LimitsExceeded","RepeatedFormatError@token_cap")
def dg(task):
    h=hashlib.sha256()
    for p in sorted(task.rglob("*")):
        if p.is_file(): h.update(str(p.relative_to(task)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
st=ROOT/'stage'/a.name; out=ROOT/'samples'/a.name
if st.exists(): shutil.rmtree(st)
(st/'tasks').mkdir(parents=True)
slugs=[s for s in Path(a.list).read_text().split() if (CAND/s/'instruction.md').exists()]
cur={}
for s in slugs:
    shutil.copytree(CAND/s,st/'tasks'/s); cur[s]=dg(st/'tasks'/s)
(st/'list.txt').write_text("\n".join(slugs)+"\n")
seeds=a.seeds.split()
print(time.strftime("%H:%M:%S"),a.name,"start",len(slugs),"tasks seeds",seeds,flush=True)
pr=subprocess.Popen(["bash",str(ROOT/"sample_seeds.sh"),str(st/'tasks'),str(st/'list.txt'),a.seeds,str(out),str(a.workers)],stdout=open(st/'sample.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
done=set(); t0=time.time()
def collect():
    n=0
    for s in slugs:
        for seed in seeds:
            if (s,seed) in done: continue
            p=out/"run"/f"{s}--seed-{seed}"/"result.json"
            if not p.exists(): continue
            try: r=json.loads(p.read_text())
            except Exception: continue
            x=r.get("agent_exit"); cat=r.get("category","missing")
            rec=dict(slug=s,seed=int(seed),dg=cur[s],category=cat,agent_exit=x,resolved=(cat=="resolved"),finished_failure=(cat=="unresolved" and x in FAIL_EXITS),secs=(r.get("timings") or {}).get("agent_seconds"),run=a.name)
            (AG/f"{s}.{seed}.{a.name}.json").write_text(json.dumps(rec)); done.add((s,seed)); n+=1
    return n
while pr.poll() is None:
    time.sleep(20); collect()
    if time.time()-t0>a.timeout:
        try: os.killpg(pr.pid,signal.SIGKILL)
        except Exception: pass
        break
    if (ROOT/'ctl'/f'agstop_{a.name}').exists():
        try: os.killpg(pr.pid,signal.SIGKILL)
        except Exception: pass
        break
collect()
res=sum(1 for f in AG.glob(f"*.{a.name}.json") if json.loads(f.read_text())["resolved"])
print(time.strftime("%H:%M:%S"),a.name,"end",len(done),"attempts recorded, resolved",res,"elapsed",round(time.time()-t0),flush=True)
