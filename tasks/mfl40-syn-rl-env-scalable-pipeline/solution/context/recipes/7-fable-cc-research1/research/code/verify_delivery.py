"""Check every delivered folder: identical to the candidate (full-directory digest) and that digest has an ok admission record.
python3 verify_delivery.py"""
import json, sys
from pathlib import Path
import state
OUT=Path('/app/output/tasks'); ROOT=Path('/tmp/forge')
n=ok=0; bad=[]
for d in sorted(OUT.iterdir()):
    if not d.is_dir(): bad.append((d.name,'not a dir')); continue
    n+=1
    c=ROOT/'candidates'/d.name
    a=state.jload(ROOT/'adm'/f'{d.name}.json') or {}
    dd=state.dg(d)
    if not c.is_dir(): bad.append((d.name,'no candidate')); continue
    if dd!=state.dg(c): bad.append((d.name,'differs from candidate')); continue
    if not (a.get('ok') and a.get('dg')==dd): bad.append((d.name,'no ok admission at this digest')); continue
    files=[p for p in d.rglob('*') if p.is_file()]
    size=sum(p.stat().st_size for p in files)
    if len(files)>200 or size>5*1024*1024: bad.append((d.name,f'limits {len(files)} files {size} bytes')); continue
    df=(d/'environment'/'Dockerfile').read_text()
    if sum(1 for l in df.splitlines() if l.strip().upper().startswith('FROM '))!=1: bad.append((d.name,'FROM lines')); continue
    ok+=1
extra=[p.name for p in Path('/app/output').iterdir() if p.name!='tasks']
print(json.dumps(dict(folders=n,ok=ok,bad=bad[:20],other_entries_under_output=extra)))
