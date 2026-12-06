from concurrent.futures import ThreadPoolExecutor
import json,os,re,subprocess,sys,time,traceback
from pathlib import Path
from api import ROOT
from refine import serialized
from sections import parse
from sharedhash import digest
from cleanroom import official,inspect_final
from selection import qualified,read
from contract_review import inspect
STORE=ROOT/'layout-recoveries';STORE.mkdir(exist_ok=True)
def run(n):
    base=STORE/n;base.mkdir(exist_ok=True)
    try:
        sources=list((ROOT/'consumer-rebuilds'/n).glob('pass-*/source.txt'))
        sources+=sorted((ROOT/'rescue'/n).glob('pass-*/merged.txt'),reverse=True)[:1]
        sources+=sorted((ROOT/'revisions'/n).glob('r2-*/merged.txt'),reverse=True)[:1]
        sources+=[ROOT/'rawrepo'/(n+'.txt')]
        for i,p in enumerate(sources):
            if not p.is_file():continue
            a=base/f'try-{i}';a.mkdir(exist_ok=True)
            parts=parse(p.read_text())
            # Only removed author sentinels and existing private overlay aliases
            # are normalized. The complete starter, feature and fixtures remain.
            for key in list(parts):
                if key.startswith('FILE ') and key[5:].split('/')[0] not in ('project','fixed','test') and 'FILE fixed/'+key[5:] in parts:
                    parts['FILE fixed/'+key[5:]]=parts.pop(key)
            blob=a/'source.txt';blob.write_text(serialized(parts))
            q=subprocess.run([sys.executable,str(ROOT/'build_one.py'),'repospec',n,str(blob),str(a/'packed'),str(a/'work')],capture_output=True,timeout=400)
            if q.returncode:
                (a/'error').write_bytes((q.stdout+q.stderr)[-3000:]);continue
            dest,j=official(a/'packed'/n,a)
            if qualified(j):
                k=digest(dest)
                qa=inspect_final(dest,k)
                if qa.get('decision')=='accept':
                    inspect(dest,k,'d');(a/'recovered').write_text(k)
                    print(time.strftime('%H:%M:%S'),n,'passed actual layout',flush=True);return
    except Exception:(base/'error').write_text(traceback.format_exc()[-1400:])
rows=read(ROOT/'selection/chosen.json',[]);has={r['name'] for r in rows}
names=set()
for f in (ROOT/'profiles').iterdir():
    if f.read_text().strip() in ('postgres','llvm-build','git-c','unixpack-c') and (ROOT/'rawrepo'/(f.name+'.txt')).exists():names.add(f.name)
for d,pat in [('progress','*.error'),('consumer-rebuilds','*/pass-0/build.error')]:
    for f in (ROOT/d).glob(pat):
        if 'ValueError: Unknown file section ' in f.read_text():names.add(f.stem if d=='progress' else f.parents[1].name)
for n in ['directory-swap','cmake-config-package-staged-install','supervisor-batch-shutdown']:names.add(n)
with ThreadPoolExecutor(max_workers=12) as pool:list(pool.map(run,[n for n in sorted(names) if n not in has and not (STORE/n).exists()]))
