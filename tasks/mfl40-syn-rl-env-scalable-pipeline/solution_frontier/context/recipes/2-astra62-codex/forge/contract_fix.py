from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from api import ROOT
from sharedhash import digest
from rollstats import getstats
from improve import go
import json,time
def main():
    live={};seen=set()
    with ThreadPoolExecutor(max_workers=24) as pool:
        while True:
            st=getstats();tasks=[]
            for r in (ROOT/'contracts').glob('*/*/report.json'):
                n=r.parent.parent.name;k=r.parent.name
                if k in seen or (ROOT/'improvelocks'/n).exists():continue
                t=ROOT/'reviewed'/n
                if not (t/'task.toml').exists() or digest(t)!=k:continue
                j=json.loads(r.read_text())
                modes=Counter(p.read_text().splitlines()[0] for p in (ROOT/'upgrades'/n).glob('*/reason.txt') if (p.parent/'finished').exists())
                if j['decision']=='repair' and modes['contract']<2:
                    why=json.dumps(j['defects'],ensure_ascii=False,indent=1)
                    tasks.append((0,n,k,'contract',why));continue
                if j['decision']=='accept' and j['depth']<=2 and modes['hard']==0:
                    vals=list(st.get((n,k),{}).values())
                    if 'F' in vals or any(list(v.values()).count('F')>=2 for (s,h),v in st.items() if s==n):continue
                    tasks.append((1,n,k,'hard','A separate reviewer inspecting the actual assembled task found the central engineering problem simple to implement directly: '+j['observable']+'. Extend this domain coherently with an integrated nonlocal or compatibility requirement, general solution and distinguishing cases.'))
            for _,n,k,m,why in sorted(tasks):
                if len(live)>=24:break
                seen.add(k);live[pool.submit(go,n,k,m,why)]=n
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(8)
if __name__=='__main__':main()
