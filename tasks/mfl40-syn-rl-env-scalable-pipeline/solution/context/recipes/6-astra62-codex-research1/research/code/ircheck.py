import json,sqlite3,subprocess
from pathlib import Path
def dump(x):return json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
def sqlbatch(impl,docs):
    with sqlite3.connect(':memory:') as db:
        db.execute('CREATE TABLE requests(id INTEGER PRIMARY KEY, payload TEXT NOT NULL)')
        db.executescript(impl)
        def read():
            c=db.execute('SELECT id, result FROM report');return sorted((i,json.loads(s)) for i,s in c)
        if read():raise ValueError('nonempty report before documents')
        for i,d in docs:db.execute('INSERT INTO requests VALUES (?,?)',(i,dump(d)))
        res=read()
        if docs:
            i,d=docs[-1]
            db.execute('DELETE FROM requests WHERE id=?',(i,))
            if read()!=[(k,v) for k,v in res if k!=i]:raise ValueError('view failed to track deletion')
        return res
def jqone(impl,d):
    r=subprocess.run(['/usr/bin/jq','-c','-f',str(impl)],input=dump(d).encode(),capture_output=True,timeout=45)
    if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-500:])
    return json.loads(r.stdout)
def exercise(m,impl,docs,model):
    original=[(17*i-41,json.loads(dump(d))) for i,d in enumerate(docs)]
    want=[(i,model.evaluate(json.loads(dump(d)))) for i,d in original]
    if m=='irsql':got=sqlbatch(Path(impl).read_text(),original)
    else:got=[(i,jqone(impl,d)) for i,d in original]
    if len(got)!=len(want):raise ValueError('number of report rows')
    for (i,a),(j,b) in zip(got,want):
        if i!=j or dump(a)!=dump(b):raise ValueError('document '+str(i)+' expected '+str(b)[:350]+' got '+str(a)[:350])
    return want
