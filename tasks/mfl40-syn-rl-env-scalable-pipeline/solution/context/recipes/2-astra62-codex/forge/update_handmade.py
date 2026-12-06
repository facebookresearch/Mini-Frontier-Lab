from pathlib import Path
import os,shutil,subprocess,sys,time
from api import ROOT
from sections import parse
from refine import serialized
from sharedhash import digest
n=sys.argv[1];d=ROOT/'handmade'/n;old=(d/'source.txt').read_text()
src=parse(old);src['FILE test/scenarios.py']=(d/'fixtures.py').read_text()
blob=d/'source-update.txt';blob.write_text(serialized(src))
ready=d/'new';q=subprocess.run([sys.executable,str(ROOT/'build_one.py'),'repospec',n,str(blob),str(ready),str(d/'newbuild')],check=True)
ver=ROOT/'revisions'/n/'final.txt';work=ROOT/'reviewed'/n;lock=ROOT/'improvelocks'/n
if ver.read_text()==old:
    for _ in range(10):
        try:lock.mkdir();break
        except FileExistsError:time.sleep(1)
    else:raise RuntimeError('source changed during the fix')
    try:
        if ver.read_text()!=old:raise ValueError('source version changed')
        os.rename(work,d/('preupdate-'+str(time.time_ns())));os.rename(ready/n,work)
        ver.write_text(blob.read_text());(d/'source.txt').write_text(blob.read_text());(ROOT/'rawrepo'/(n+'.txt')).write_text(blob.read_text())
        print('installed',n,digest(work))
    finally:lock.rmdir()
