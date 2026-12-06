"""Copy the ranked candidates into /app/output/tasks (at most 400), only those whose current files passed the harness
admission check.   python3 deliver.py <ranking file: one slug per line, best first> [--max 400] [--allow-unadmitted]"""
import argparse, json, shutil, hashlib, subprocess, sys, time
from pathlib import Path
ROOT=Path('/tmp/forge'); CAND=ROOT/'candidates'; ADM=ROOT/'adm'; OUT=Path('/app/output/tasks')
P=argparse.ArgumentParser();P.add_argument("ranking");P.add_argument("--max",type=int,default=400)
a=P.parse_args()
def dg(task):
    h=hashlib.sha256()
    for p in sorted(task.rglob("*")):
        if p.is_file(): h.update(str(p.relative_to(task)).encode()); h.update(p.read_bytes())
    return h.hexdigest()[:16]
slugs=[s for s in Path(a.ranking).read_text().split() if s]
chosen=[]
for s in slugs:
    d=CAND/s
    if not d.is_dir(): continue
    try: ad=json.loads((ADM/f"{s}.json").read_text())
    except Exception: continue
    if not ad.get("ok") or ad.get("dg")!=dg(d): continue
    chosen.append(s)
    if len(chosen)>=a.max: break
new=OUT.parent/'tasks.new'
if new.exists(): shutil.rmtree(new)
new.mkdir(parents=True)
for s in chosen:
    shutil.copytree(CAND/s,new/s,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
OUT.mkdir(parents=True,exist_ok=True)
# /app/output/tasks itself cannot be renamed (lower overlay layer), so synchronise its entries one by one
for e in list(OUT.iterdir()):
    if e.name not in chosen:
        shutil.rmtree(e) if e.is_dir() else e.unlink()
for s in chosen:
    if (OUT/s).is_dir() and dg(OUT/s)==dg(new/s): continue
    if (OUT/s).exists(): shutil.rmtree(OUT/s)
    (new/s).rename(OUT/s)
shutil.rmtree(new)
(ROOT/'delivered.json').write_text(json.dumps(dict(time=time.time(),slugs=chosen,dg={s:dg(OUT/s) for s in chosen})))
print(time.strftime("%H:%M:%S"),"delivered",len(chosen),"of",len(slugs),"ranked")
r=subprocess.run(["python3","/opt/rsi/check_submission.py"],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
print(r.stdout[-1500:])
