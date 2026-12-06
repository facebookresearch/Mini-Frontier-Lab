"""Exercise the installed SQLite projection after every append."""
from pathlib import Path
import sqlite3,json
def bag(rows):return sorted([list(r) for r in rows],key=lambda x:json.dumps(x,ensure_ascii=True))
def load_impl(path):return Path(path).read_text()
def snapshots(impl,d,m,schema):
    with sqlite3.connect(':memory:') as c:
        c.execute('PRAGMA foreign_keys=ON')
        c.execute('PRAGMA recursive_triggers=OFF')
        c.executescript(schema);c.executescript(impl)
        if c.execute("select type from sqlite_master where name='projection' collate nocase").fetchone()!=('table',):
            raise ValueError('projection must be a materialized table')
        events=[]
        for row in [None,*d]:
            if row is not None:
                r=tuple(row)
                c.execute('insert into events values ('+','.join('?'*len(r))+')',r);events.append(r)
            q=c.execute('select * from projection')
            if [x[0] for x in q.description]!=list(m.COLUMNS):raise ValueError('wrong column names or order')
            got=bag(q.fetchall());reference=bag(m.replay(list(events)))
            if any(type(v) not in (str,int,type(None)) for row in reference for v in row):raise ValueError('illegal report scalar')
            # FIFO input log must be preserved as inserted.
            if bag(c.execute('select * from events'))!=bag(events):raise ValueError('input log changed')
            yield got,reference
