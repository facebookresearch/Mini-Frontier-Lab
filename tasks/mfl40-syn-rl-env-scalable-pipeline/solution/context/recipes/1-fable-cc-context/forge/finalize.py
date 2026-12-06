"""Verify the delivered folders against admission records: python3 finalize.py [--fix]  (--fix removes folders without a valid admission)"""
import json,sys,os,shutil
from pathlib import Path
sys.path.insert(0,'/tmp/forge')
from feat import dg, jload, ROOT
OUT=Path('/app/output/tasks'); bad=[]; n=0; big=[]
for d in sorted(OUT.iterdir()):
    if not d.is_dir(): bad.append((d.name,'not a dir')); continue
    n+=1
    a=jload(ROOT/'adm'/f'{d.name}.json'); cur=dg(d)
    if not a or a.get('dg')!=cur or not a.get('ok'): bad.append((d.name,'no valid admission for delivered digest'))
    cd=ROOT/'candidates'/d.name
    if not cd.exists() or dg(cd)!=cur: bad.append((d.name,'differs from candidate'))
    files=[p for p in d.rglob('*') if p.is_file()]; size=sum(p.stat().st_size for p in files)
    if len(files)>200 or size>5*1024*1024: big.append((d.name,len(files),size))
    for req in ('instruction.md','task.toml','environment/Dockerfile','solution/solve.sh','tests/test.sh'):
        if not (d/req).exists(): bad.append((d.name,'missing '+req))
print('folders',n,'bad',len(bad),'over limits',len(big))
for b in bad[:30]: print(' ',b)
print('other entries under /app/output:',[p.name for p in Path('/app/output').iterdir() if p.name!='tasks'])
if '--fix' in sys.argv:
    for name in {b[0] for b in bad}|{b[0] for b in big}:
        shutil.rmtree(OUT/name,ignore_errors=True); print('removed',name)
    print('folders now',len(list(OUT.iterdir())))
