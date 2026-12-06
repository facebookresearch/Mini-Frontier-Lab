"""Public acquisition schema and readout law for an integrating field logger."""
import sqlite3
DDL="""
CREATE TABLE config_word(slot INTEGER PRIMARY KEY,value INTEGER NOT NULL);
CREATE TABLE adjustment(slot INTEGER PRIMARY KEY,lo INTEGER NOT NULL,hi INTEGER NOT NULL);
CREATE TABLE pulse(id INTEGER PRIMARY KEY);
CREATE TABLE pulse_word(pulse_id INTEGER NOT NULL,slot INTEGER NOT NULL,value INTEGER NOT NULL,PRIMARY KEY(pulse_id,slot));
CREATE TABLE readout(id INTEGER PRIMARY KEY,kind TEXT NOT NULL,bias INTEGER NOT NULL,quantum INTEGER NOT NULL,observed INTEGER NOT NULL);
CREATE TABLE tap(readout_id INTEGER NOT NULL,ord INTEGER NOT NULL,pulse_id INTEGER NOT NULL,gain INTEGER NOT NULL,PRIMARY KEY(readout_id,ord));
"""
def weighted_counter(kind,bias,quantum,links,values,larger=max,smaller=min,divide=lambda a,b:a//b):
    series=[g*values[p] for p,g in links]
    if kind=='integral':v=sum(series)
    elif kind=='peak':v=series[0];v=_fold(larger,v,series[1:])
    elif kind=='excursion':v=_fold(larger,series[0],series[1:])-_fold(smaller,series[0],series[1:])
    elif kind=='edges':
        v=0;last=0
        for p,g in links:
            v+=g*(values[p]-last);last=values[p]
    elif kind=='hold':
        v=series[0]
        for z in series[1:]:v=larger(z,v-quantum)
    else:raise ValueError(kind)
    return divide(bias+v,quantum)
def _fold(f,a,xs):
    for x in xs:a=f(a,x)
    return a
def load(path):
    db=sqlite3.connect(path)
    try:
        c=[r[0] for r in db.execute('select value from config_word order by slot')]
        b=list(db.execute('select lo,hi from adjustment order by slot'))
        p={k:[] for k, in db.execute('select id from pulse')}
        for k,_,v in db.execute('select pulse_id,slot,value from pulse_word order by pulse_id,slot'):p[k].append(v)
        taps={k:[] for k, in db.execute('select id from readout')}
        for k,_,q,g in db.execute('select readout_id,ord,pulse_id,gain from tap order by readout_id,ord'):taps[k].append((q,g))
        groups=[(k,kind,bias,div,taps[k],obs) for k,kind,bias,div,obs in db.execute('select id,kind,bias,quantum,observed from readout order by id')]
        return c,b,p,groups
    finally:db.close()
def check(input_path,output_path,reading):
    c,b,p,groups=load(input_path)
    db=sqlite3.connect(output_path)
    try:a=list(db.execute('select slot,value from trim order by slot'));v=list(db.execute('select pulse_id,value from predicted order by pulse_id'))
    finally:db.close()
    if any(type(z)!=int for row in a+v for z in row) or [k for k,_ in a]!=list(range(len(b))) or [k for k,_ in v]!=sorted(p):return False
    x=[z for _,z in a]
    if not all(lo<=val<=hi for val,(lo,hi) in zip(x,b)):return False
    values={k:reading(x,q,c) for k,q in p.items()}
    return dict(v)==values and all(weighted_counter(kind,bias,div,links,values)==obs for _,kind,bias,div,links,obs in groups)
