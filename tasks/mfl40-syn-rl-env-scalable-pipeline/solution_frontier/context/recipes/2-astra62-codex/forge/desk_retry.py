from concurrent.futures import ThreadPoolExecutor
from api import ROOT
from sharedhash import digest
import time
from desk import run
def again(p):
    k=p.parent.name;n=p.parent.parent.name
    if (p.parent/'result.json').exists():return
    t=p.parent/'task'
    if not t.exists() or digest(t)!=k:return
    # The original published location may have advanced; here use the saved exact snapshot.
    import shutil
    q=ROOT/'desk-resume'/k/n;q.parent.mkdir(parents=True,exist_ok=True)
    if not q.exists():shutil.copytree(t,q)
    run(q,k)
seen=set()
while True:
    items=[]
    for f in (ROOT/'desk').glob('*/*/error'):
        if f in seen or (f.parent/'result.json').exists() or not (f.parent/'implementation.txt').exists():continue
        if 'no path sections' in f.read_text():
            seen.add(f);items.append(f)
    with ThreadPoolExecutor(max_workers=5) as pool:list(pool.map(again,items))
    time.sleep(15)
