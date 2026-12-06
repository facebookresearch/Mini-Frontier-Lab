"""fc_delta.py: which delivered folders still lack a passing staged harness check at their exact digest?
   python3 fc_delta.py [--write <list file>] [--stage <dir for the delta copy>]"""
import json,sys,glob,shutil
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
from feat import dg
OUT=Path('/app/output/tasks'); ST=Path('/tmp/forge/stage')
passed={}; failed={}
for res in glob.glob(str(ST/'final_*'/'check_results'/'*'/'task.json')):
    p=Path(res); slug=p.parent.name; staged=p.parent.parent.parent/'tasks'/slug
    try: r=json.loads(p.read_text())
    except Exception: continue
    if not staged.exists(): continue
    d=dg(staged); ok=bool(r.get('admitted')) and not r.get('probe_pass')
    (passed if ok else failed).setdefault(slug,set()).add(d)
need=[]; bad=[]; n=0
for d in sorted(OUT.iterdir()):
    if not d.is_dir(): continue
    n+=1; cur=dg(d)
    if cur in passed.get(d.name,()): continue
    if cur in failed.get(d.name,()): bad.append(d.name); continue
    need.append(d.name)
print('delivered',n,'verified',n-len(need)-len(bad),'failed',len(bad),bad[:20],'unverified',len(need))
if '--stage' in sys.argv:
    st=Path(sys.argv[sys.argv.index('--stage')+1]); shutil.rmtree(st,ignore_errors=True); (st/'tasks').mkdir(parents=True)
    for s in need: shutil.copytree(OUT/s,st/'tasks'/s)
    (st/'list.txt').write_text("\n".join(need)+"\n"); print('staged',len(need),'at',st)
if '--remove-failed' in sys.argv:
    for s in bad: shutil.rmtree(OUT/s,ignore_errors=True); print('removed',s)
