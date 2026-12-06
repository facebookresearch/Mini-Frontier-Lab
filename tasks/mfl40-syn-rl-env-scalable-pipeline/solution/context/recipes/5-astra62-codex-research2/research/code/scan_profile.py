"""Build a field database from the published device exercise and a scan itinerary."""
import random,sqlite3
from scan_book import weighted_counter,DDL
import profiles
def build(path,seed,level,reading):
    data=profiles.make(seed,level);c,lo,hi,planted,pulses=[data[k] for k in ('config','lo','hi','planted','probes')]
    g=random.Random(seed^0x91e3aa4f);ids=g.sample(range(27,8027),len(pulses));values={k:reading(planted,q,c) for k,q in zip(ids,pulses)}
    db=sqlite3.connect(path);db.executescript(DDL)
    db.executemany('insert into config_word values(?,?)',enumerate(c));db.executemany('insert into adjustment values(?,?,?)',((i,l,h) for i,(l,h) in enumerate(zip(lo,hi))))
    db.executemany('insert into pulse values(?)',((x,) for x in ids));db.executemany('insert into pulse_word values(?,?,?)',((k,i,v) for k,q in zip(ids,pulses) for i,v in enumerate(q)))
    # The calibration sweep visits some pulses in isolation, the rest through coupled channels.
    prev=None
    for i,k in enumerate(ids):
        if i%5 in (0,3) or prev is None:links=[(k,1)]
        else:links=[(prev,g.choice([-2,-1,1,2])),(k,1)]
        kind='integral';bias=g.randrange(-8,9);div=1
        record(db,2*i+1,kind,bias,div,links,values)
        prev=k
    for i in range(min(len(ids),36)):
        kind=['peak','excursion','edges','hold','integral'][i%5];div=g.randrange(1,7);bias=g.randrange(-12,13)
        links=[(k,g.choice([-2,-1,1,2,3])) for k in g.sample(ids,min(len(ids),2+i%4))]
        record(db,2*i+2,kind,bias,div,links,values)
    db.commit();db.close();return planted,values
def record(db,k,kind,bias,div,links,values):
    val=weighted_counter(kind,bias,div,links,values)
    db.execute('insert into readout values(?,?,?,?,?)',(k,kind,bias,div,val));db.executemany('insert into tap values(?,?,?,?)',((k,i,q,g) for i,(q,g) in enumerate(links)))
