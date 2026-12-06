"""Construct mixed-channel logger acquisitions with several probes in every readout."""
import sqlite3,random
import profiles
from scan_book import DDL,weighted_counter
def build(path,seed,level,reading):
    prof=profiles.make(seed,level);c,lo,hi,x,qs=[prof[k] for k in ('config','lo','hi','planted','probes')]
    if len(qs)<3:raise ValueError('this logging profile needs at least three probes')
    g=random.Random(seed^0xBA76D52A);ids=g.sample(range(31,17031),len(qs));ys={k:reading(x,q,c) for k,q in zip(ids,qs)};db=sqlite3.connect(path);db.executescript(DDL)
    db.executemany('insert into config_word values(?,?)',enumerate(c));db.executemany('insert into adjustment values(?,?,?)',((i,l,h) for i,(l,h) in enumerate(zip(lo,hi))))
    db.executemany('insert into pulse values(?)',((i,) for i in ids));db.executemany('insert into pulse_word values(?,?,?)',((p,j,v) for p,q in zip(ids,qs) for j,v in enumerate(q)))
    # Only the first floor(n/3) integrated channels are unquantized equalities.
    order=g.sample(ids,len(ids));n=len(ids);m=max(1,n//3)
    for j in range(m+n+min(n,12)):
        if j<m:
            a=order[3*j%n];b=order[(3*j+1)%n];kind='integral';div=1;links=[(a,1),(b,g.choice([-2,-1,1,2]))]
        else:
            kind=('peak','hold','integral','edges','excursion')[(j-m)%5]
            div=g.choice([2,3,4,5]);a=order[(j-m)%n];bs=g.sample([x for x in ids if x!=a],min(n-1,2+(j%2)));links=[(p,g.choice([-3,-2,-1,1,2,3])) for p in [a,*bs]]
        bias=g.randrange(-10,11);key=47+5*j;obs=weighted_counter(kind,bias,div,links,ys)
        db.execute('insert into readout values(?,?,?,?,?)',(key,kind,bias,div,obs));db.executemany('insert into tap values(?,?,?,?)',((key,i,p,gain) for i,(p,gain) in enumerate(links)))
    db.commit();db.close();return x,ys
