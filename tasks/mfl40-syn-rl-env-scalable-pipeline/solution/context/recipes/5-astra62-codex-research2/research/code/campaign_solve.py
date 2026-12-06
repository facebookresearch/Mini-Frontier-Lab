from pathlib import Path
import sys,json,functools,time
from replay import accepts,advance,clips,bind
from symengine import Model,sym,numeric
import z3 as Z
def symbolic(book,cell,source,exact=False):
    m=Model(source,exact);q=Z.Solver();q.set(timeout=19500 if not exact else 23500)
    X=[];states=[u['initial'] for u in book['units']];cost=0
    for t,menu in enumerate(book['menus']):
        a=Z.Int('command_'+str(t));X.append(a);q.add(Z.Or([a==v for v in menu]));ns=[]
        for u,(s,unit) in enumerate(zip(states,book['units'])):
            vector=list(s)+[a];cfg=unit['config']
            guard=numeric(m.measure(vector,[t,-1],cfg));fee=Z.simplify(numeric(m.measure(vector,[t,-2],cfg))+Z.IntVal(0))
            q.add(guard!=0,fee>=0);cost=cost+fee;row=[]
            for j in range(len(s)):
                v=Z.Int(f's_{t+1}_{u}_{j}');expr=numeric(m.measure(vector,[t,j],cfg))
                q.add(v==Z.simplify(expr+Z.IntVal(0)));row.append(v)
            ns.append(row)
        states=ns
        for after,u,j,lo,hi in book['windows']:
            if after==t+1:q.add(states[u][j]>=lo,states[u][j]<=hi)
    q.add(cost<=book['budget'])
    if q.check()==Z.sat:
        sol=q.model();v=[sol.eval(a,model_completion=True).as_long() for a in X]
        if accepts(book,v,cell):return v
def search(book,cell):
    initial=tuple(tuple(u['initial']) for u in book['units']);cfg=[u['config'] for u in book['units']]
    H=len(book['menus']);budget=book['budget'];checks=book['windows'];memo={};start=time.monotonic();count=0
    def dfs(t,s,used):
        nonlocal count
        if t==H:return []
        key=t,s
        if memo.get(key,budget+1)<=used:return None
        memo[key]=used;count+=1
        if count>125000 or count%128==0 and time.monotonic()-start>24:raise TimeoutError
        cand=[]
        for a in book['menus'][t]:
            nex=advance(s,cfg,a,t,cell)
            if nex is None:continue
            rows,cost=nex
            if used+cost>budget or not clips(rows,checks,t+1):continue
            dist=sum(max(0,l-rows[u][j],rows[u][j]-h)/(tt-t) for tt,u,j,l,h in checks if tt>t)
            cand.append((dist,cost,a,tuple(tuple(r) for r in rows)))
        for _,cost,a,nexts in sorted(cand):
            suffix=dfs(t+1,nexts,used+cost)
            if suffix is not None:return [a,*suffix]
        return None
    return dfs(0,initial,0)
def main():
    book=json.loads(Path(sys.argv[1]).read_bytes());cell=bind(Path('/work/libtwin.so'));source=Path(__file__).with_name('equations.py').read_text()
    try:v=symbolic(book,cell,source)
    except (ValueError,TypeError,IndexError,Z.Z3Exception):v=None
    if v is None:
        try:v=search(book,cell)
        except TimeoutError:pass
    if v is None:v=symbolic(book,cell,source,True)
    if v is None or not accepts(book,v,cell):raise ValueError('no plan found')
    print(json.dumps(v))
if __name__=='__main__':main()
