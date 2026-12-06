"""Uninformed chronological DFS with feasibility/cost/checkpoint pruning, on actual public cell transitions."""
from pathlib import Path
import os,sys,time,random,json
sys.path.insert(0,'/work');from replay import bind,advance,clips,accepts
from exercise import build
def search(book,cell,cap=7000,seconds=2.0):
    b=book['budget'];windows=book['windows'];menu=book['menus'];cfg=[x['config'] for x in book['units']];seen={};calls=0;start=time.process_time()
    def dfs(t,st,cost):
        nonlocal calls
        if t==len(menu):return []
        key=t,tuple(tuple(row) for row in st)
        if seen.get(key,b+1)<=cost:return None
        seen[key]=cost
        for a in menu[t]:
            calls+=1
            if calls>cap or calls%32==0 and time.process_time()-start>seconds:raise TimeoutError
            nex=advance(st,cfg,a,t,cell)
            if nex is None:continue
            rows,fee=nex
            if fee+cost>b or not clips(rows,windows,t+1):continue
            path=dfs(t+1,rows,cost+fee)
            if path is not None:return [a,*path]
        return None
    try:ans=dfs(0,[u['initial'] for u in book['units']],0);ok=ans is not None and accepts(book,ans,cell)
    except TimeoutError:ok=False
    return {'found':ok,'calls':calls,'cpu':round(time.process_time()-start,4)}
def main():
    cell=bind('/work/libtwin.so');levels=int(os.environ.get('MAX_LEVEL','4'));seed=int(os.environ.get('CTRL_SEED','412414124'));g=random.Random(seed);out=[]
    for i in range(int(os.environ.get('CTRL_TRIALS','7'))):
        n=g.randrange(1<<60);book=build(n,1+i%levels,cell);j=search(book,cell,int(os.environ.get("NODE_CAP","7000")),float(os.environ.get("CPU_CAP","2")));j.update(seed=n,level=1+i%levels,horizon=len(book['menus']));out.append(j)
    print(json.dumps(out))
if __name__=='__main__':main()
