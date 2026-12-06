import json
from pathlib import Path
d=Path('/author')
names=set(json.loads(Path('/tooling/files.json').read_text()))
more=d/'include-new.txt'
if more.is_file():
    for line in more.read_text().splitlines():
        k=line.strip()
        if k and k.startswith(('project/','fixed/','test/')):names.add(k)
out={};size=0
for k in sorted(names):
    p=Path(k)
    if p.is_absolute() or '..' in p.parts or not p.parts:raise ValueError(k)
    f=d/p
    if f.is_symlink() or not f.is_file():continue
    if f.stat().st_size>450000 or any(x.is_symlink() for x in f.parents):raise ValueError(k)
    s=f.read_text()
    size+=len(s)
    if size>1200000:raise ValueError('source export too large')
    out[k]=s
print(json.dumps(out,allow_nan=False))
