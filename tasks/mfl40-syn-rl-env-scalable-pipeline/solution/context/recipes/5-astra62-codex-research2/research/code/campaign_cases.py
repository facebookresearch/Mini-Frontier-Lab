"""Produce a feasible job by executing actual legal field campaigns on the published layout."""
import random
from layout import layout
from replay import advance
def build(seed,level,cell):
    l=layout(seed,level);units=l['units'];menus=l['menus'];g=random.Random(seed^8635081918267)
    assert 1<=len(units)<=3 and 3<=len(menus)<=18
    for u in units:assert 2<=len(u['initial'])<=24 and len(u['config'])<=128 and all(type(x)==int and abs(x)<=2**40 for x in u['initial']+u['config'])
    assert all(isinstance(m,list) and 1<=len(m)<=20 and len(set(m))==len(m) and all(type(x)==int and abs(x)<=2**30 for x in m) for m in menus)
    configs=[u['config'] for u in units]
    for attempt in range(12):
        st=[u['initial'] for u in units];trace=[st];cost=0;plan=[]
        for t,menu in enumerate(menus):
            moves=[]
            for a in menu:
                v=advance(st,configs,a,t,cell)
                if v is not None:moves.append((a,*v))
            if not moves:break
            active=[v for v in moves if v[0]!=0 and v[1]!=st]
            a,st,price=g.choice(active if active and g.randrange(5)!=0 else moves);trace.append(st);cost+=price;plan.append(a)
        if len(plan)==len(menus):break
    else:raise ValueError('no complete exercise for this layout')
    H=len(menus);checks=[]
    for t in sorted({H,max(1,H//2),max(1,(3*H)//4)}):
        for u,row in enumerate(trace[t]):
            ids=list(range(len(row)));g.shuffle(ids)
            ids.sort(key=lambda j:row[j]==units[u]['initial'][j])
            for j in ids[:max(1,(2*len(row)+2)//3) if t==H else max(1,len(row)//4)]:
                radius=0 if t==H or g.randrange(2)==0 else 1
                checks.append([t,u,j,row[j]-radius,row[j]+radius])
    return {'units':units,'menus':menus,'windows':checks,'budget':cost+g.randrange(1+max(0,min(5,cost//12)))}
