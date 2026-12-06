"""Background admission (format, offline build, oracle x2, nop x2, regrade, probe) for candidates that have no valid
admission record at their current digest.  python3 admloop.py [--batch 40] [--workers 40] [--all]"""
import argparse, json, os, shutil, subprocess, signal, time, hashlib
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; ADM=ROOT/'adm'; PROG=ROOT/'progress'
P=argparse.ArgumentParser(); P.add_argument("--batch",type=int,default=40); P.add_argument("--workers",type=int,default=40); P.add_argument("--all",action="store_true")
a=P.parse_args()
def dg(task):
    h=hashlib.sha256()
    for rel in ("instruction.md","tests/cases.py","solution/solve.sh"):
        p=task/rel
        if p.exists(): h.update(p.read_bytes())
    return h.hexdigest()[:16]
n=0
while True:
    if (ROOT/'ctl'/'adm_stop').exists(): break
    todo=[]
    for d in sorted(CAND.iterdir()):
        slug=d.name
        if not d.is_dir() or not (d/'instruction.md').exists(): continue
        if (PROG/f"{slug}.qpass").exists(): continue
        fin=(PROG/f"{slug}.final").exists()
        if not a.all and not (PROG/f"{slug}.audit").exists(): continue
        cur=dg(d)
        try:
            ad=json.loads((ADM/f"{slug}.json").read_text())
            if ad.get("dg")==cur: continue
        except Exception: pass
        try: nl=(d/"solution"/"solve.sh").read_text().count("\n")
        except Exception: nl=0
        todo.append((0 if fin else 1,-nl,slug,cur))
    todo.sort(); todo=todo[:a.batch]
    if len(todo)<(1 if (ROOT/'ctl'/'adm_flush').exists() else 8): time.sleep(10); continue
    n+=1; st=ROOT/'stage'/f'adm{n:03d}'
    if st.exists(): shutil.rmtree(st)
    (st/'tasks').mkdir(parents=True)
    cur_of={}
    for _,_,slug,cur in todo:
        shutil.copytree(CAND/slug,st/'tasks'/slug); cur_of[slug]=dg(st/'tasks'/slug)
    (st/'list.txt').write_text("\n".join(cur_of)+"\n")
    pr=subprocess.Popen(["bash","/app/harness/check_tasks.sh",str(st/'tasks'),str(st/'list.txt'),str(a.workers)],stdout=open(st/'check.log','w'),stderr=subprocess.STDOUT,start_new_session=True)
    try: pr.wait(timeout=420)
    except subprocess.TimeoutExpired:
        try: os.killpg(pr.pid,signal.SIGKILL)
        except Exception: pass
        pr.wait()
    ok=bad=0
    for slug,cur in cur_of.items():
        try: r=json.loads((st/'check_results'/slug/'task.json').read_text())
        except Exception: continue
        good=bool(r.get("admitted")) and not r.get("probe_pass")
        # do not overwrite a record another process wrote for the same digest
        try:
            ad=json.loads((ADM/f"{slug}.json").read_text())
            if ad.get("dg")==cur and ad.get("ok"): ok+=1; continue
        except Exception: pass
        (ADM/f"{slug}.json").write_text(json.dumps(dict(dg=cur,ok=good,seconds=r.get("seconds"),oracle=r.get("oracle"),nop=r.get("nop"),regrade=r.get("regrade"),probe=r.get("probe_pass"),error=r.get("error"),errors=r.get("errors"),by="admloop")))
        ok+=good; bad+=(not good)
    print(time.strftime("%H:%M:%S"),f"adm batch {n}: {len(cur_of)} checked, ok {ok}, bad {bad}",flush=True)
    shutil.rmtree(st/'tasks',ignore_errors=True)
