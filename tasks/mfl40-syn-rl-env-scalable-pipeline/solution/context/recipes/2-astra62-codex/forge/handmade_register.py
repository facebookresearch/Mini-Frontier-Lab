import sys,os,shutil,json,subprocess,time
from pathlib import Path
from api import ROOT
from refine import serialized
from sharedhash import digest
n,program,brief=sys.argv[1:4]
d=ROOT/'handmade'/n
s={'TICKET':(d/'TICKET.md').read_text(),'FILE fixed/'+program:(d/program).read_text(),'FILE test/scenarios.py':(d/'fixtures.py').read_text()}
for fp in sorted((d/'public').rglob('*')):
    if fp.is_file():s['FILE project/'+str(fp.relative_to(d/'public'))]=fp.read_text()
for k,v in [('queue','repospec'),('ideas',brief),('profiles','py')]:
    dest=ROOT/k/n
    if dest.exists() and dest.read_text()!=v:raise RuntimeError('slug collision')
    dest.write_text(v)
blob=d/'source.txt';blob.write_text(serialized(s))
dest=d/'packed';dest.mkdir(exist_ok=True)
subprocess.run([sys.executable,str(ROOT/'build_one.py'),'repospec',n,str(blob),str(dest),str(d/'build')],check=True)
r=ROOT/'revisions'/n;r.mkdir(exist_ok=True)
raw=ROOT/'rawrepo'/(n+'.txt')
if not (ROOT/'reviewed'/n).is_dir():
    (r/'final.txt').write_text(blob.read_text())
    os.rename(dest/n,ROOT/'reviewed'/n)
raw.write_text(blob.read_text())
print('packaged and cross-checked',n,flush=True)
