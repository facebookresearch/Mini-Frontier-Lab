"""Run a parameterized live report against an independent copy of the source data."""
import sqlite3,itertools,json,re
def key(s):
    if not re.fullmatch(r'[a-zA-Z_][a-zA-Z_0-9]*',s):raise ValueError('invalid SQLite identifier: '+s)
    return '"'+s+'"'
def dump(x):return json.dumps(x,ensure_ascii=True,sort_keys=True,allow_nan=False,separators=(',',':'))
def db(schema,j):
    c=sqlite3.connect(':memory:');c.execute('pragma foreign_keys=on');c.execute('pragma recursive_triggers=off');c.execute('pragma automatic_index=on');c.executescript(schema)
    for table,rows in j['initial'].items():
        cols=list(c.execute('pragma table_info('+key(table)+')'))
        if not cols:raise ValueError('unknown source table '+table)
        c.executemany('insert into '+key(table)+' values ('+','.join('?' for _ in cols)+')',rows)
    c.commit()
    return c
def scan(cur):
    cols=[x[0] for x in cur.description]
    rows=sorted((list(r) for r in cur.fetchall()),key=dump)
    if any(type(v) not in (int,str,type(None)) for r in rows for v in r):raise ValueError('outside public scalar types')
    return dict(columns=cols,rows=rows)
def limited(c,fn,callbacks,label):
    count=0
    def cb():
        nonlocal count
        count+=1;return count>callbacks
    c.set_progress_handler(cb,100)
    try:return fn(),count
    except sqlite3.Error as e:raise ValueError(label+' '+str(e)+' (progress callbacks observed '+str(count)+')') from e
    finally:c.set_progress_handler(None,0)
def obs(c,sql,args,cap):
    c.execute('pragma query_only=on')
    try:return limited(c,lambda:scan(c.execute(sql,args)),cap,'read')
    finally:c.execute('pragma query_only=off')
def contents(c,tables):
    return {k:sorted((list(r) for r in c.execute('select * from '+key(k))),key=dump) for k in tables}
def test(schema,ops,baseline,prepare,query,j,measure=False,impact=False):
    assert set(j)=={'initial','stream'};a=db(schema,j);b=db(schema,j);names=[r[0] for r in a.execute("select name from sqlite_schema where type='table' and name not like 'sqlite_%'")]
    extra=db(schema,j) if measure else None
    if extra:
        for t in names:
            for row in extra.execute('pragma table_info('+key(t)+')').fetchall():
                col=row[1];extra.execute('create index '+key('_bench_i_'+str(len(extra.execute("select 1 from sqlite_schema").fetchall())))+' on '+key(t)+'('+key(col)+')')
    met={'reads':0,'edits':0,'max_read_callbacks':0,'max_indexed_baseline_callbacks':0,'max_edit_callbacks':0,'immediate_effects':0}
    try:
        limited(b,lambda:b.executescript(prepare),1800000,'preparation')
        if contents(a,names)!=contents(b,names):raise ValueError('installation changed source data')
        if not re.search(r'\bselect\b',query,re.I):raise ValueError('read must be a SELECT')
        sample=[];witnesses=[row[1:] for row in j['stream'] if row[0]=='?'][:7]
        for event in j['stream']:
            op,*v=event
            if op=='?':
                res,_=obs(a,baseline,v,2000000);got,q=obs(b,query,v,240)
                if got!=res:raise ValueError('read differs; arguments '+str(v)[:230]+' expected '+str(res)[:280]+' got '+str(got)[:280])
                sample.append(res);met['reads']+=1;met['max_read_callbacks']=max(q,met['max_read_callbacks'])
                if extra:
                    _,q=obs(extra,baseline,v,2000000);met['max_indexed_baseline_callbacks']=max(q,met['max_indexed_baseline_callbacks'])
            else:
                before=[obs(a,baseline,pr,2000000)[0] for pr in witnesses] if impact else []
                a.execute(ops[op],v)
                _,q=limited(b,lambda:b.execute(ops[op],v).fetchall(),600,'mutation '+op);met['edits']+=1;met['max_edit_callbacks']=max(q,met['max_edit_callbacks'])
                if extra:extra.execute(ops[op],v)
                if impact and any(obs(a,baseline,pr,2000000)[0]!=z for pr,z in zip(witnesses,before)):met['immediate_effects']+=1
        if contents(a,names)!=contents(b,names):raise ValueError('mutation/installation changed source data')
        return sample,met
    finally:
        a.close();b.close()
        if extra:extra.close()
