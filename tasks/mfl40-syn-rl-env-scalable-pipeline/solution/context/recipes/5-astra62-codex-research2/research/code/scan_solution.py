import sqlite3,sys
from pathlib import Path
from scan_book import load,weighted_counter
from readback import reading
from symengine import Model,sym,choose
import z3
def recover(inp,out):
    c,b,p,groups=load(inp)
    # Reconstruct individual readings from the logger's unit-gain integral path when available.
    # Other admissible counter sets are handled by direct exact constraints.
    known={}
    for it in range(len(p)+1):
        changed=False
        for _,mode,bias,div,links,v in groups:
            if mode not in ('integral','edges') or div!=1:continue
            coef={}
            for i,(j,w) in enumerate(links):
                coef[j]=coef.get(j,0)+w
                if mode=='edges' and i:coef[links[i-1][0]]=coef.get(links[i-1][0],0)-w
            missing=[(k,g) for k,g in coef.items() if k not in known and g]
            if len(missing)==1:
                k,g=missing[0];num=v-bias-sum(w*known[t] for t,w in coef.items() if t in known)
                if num%g==0:known[k]=num//g;changed=True
        if not changed:break
    for exact in [False,True]:
        m=Model(Path(__file__).with_name('equations.py').read_text(),exact);s=z3.Solver()
        x=[z3.Int('x'+str(i)) for i in range(len(b))]
        for a,(l,h) in zip(x,b):s.add(a>=l,a<=h)
        vs={k:m.measure(x,q,c) for k,q in p.items()}
        for k,val in known.items():s.add(vs[k]==val)
        for _,kind,bias,div,links,val in groups:
            if all(k in known for k,w in links):continue
            e=weighted_counter(kind,bias,div,links,vs,lambda a,b:choose(a>b,a,b),lambda a,b:choose(a<b,a,b),lambda a,b:a/b if sym(a) else a//b)
            s.add(e==val)
        if s.check()!=z3.sat:continue
        model=s.model();xx=[model.eval(y,model_completion=True).as_long() for y in x];vv={k:reading(xx,q,c) for k,q in p.items()}
        if not all(weighted_counter(kind,bias,div,links,vv)==val for _,kind,bias,div,links,val in groups):continue
        db=sqlite3.connect(out);db.executescript('CREATE TABLE trim(slot INTEGER PRIMARY KEY,value INTEGER); CREATE TABLE predicted(pulse_id INTEGER PRIMARY KEY,value INTEGER);')
        db.executemany('insert into trim values(?,?)',enumerate(xx));db.executemany('insert into predicted values(?,?)',vv.items());db.commit();db.close();return
    raise ValueError('no calibration proved')
if __name__=='__main__':recover(*sys.argv[1:])
