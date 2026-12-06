"""Acceptance helpers shared by the worked examples and the black-box verifier."""
import collections
import json
import os
from pathlib import Path
import resource
import sqlite3
import subprocess
import tempfile

def dump(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(',', ':'))

def bag(rows):
    # Values in the report are integers, strings and SQL NULL. Row order is immaterial.
    return sorted([list(r) for r in rows], key=dump)

def fill(conn, db, schema_tables):
    if not set(db) <= set(schema_tables):
        raise ValueError('fixture has a table outside the schema')
    for name in schema_tables:
        quoted='"'+name.replace('"','""')+'"'
        ncol=len(conn.execute('PRAGMA table_info('+quoted+')').fetchall())
        conn.executemany('INSERT INTO '+quoted+' VALUES ('+','.join('?'*ncol)+')', db.get(name, []))

def sqlout(schema, program, db, columns):
    with sqlite3.connect(':memory:') as conn:
        conn.executescript(schema)
        tables=[r[0] for r in conn.execute("select name from sqlite_schema where type='table' and name not like 'sqlite_%'")]
        # Install before the input is loaded: a view must track the live tables.
        conn.executescript(program)
        fill(conn, db, tables)
        cursor=conn.execute('SELECT * FROM report')
        if [d[0] for d in cursor.description] != list(columns):
            raise ValueError('report column names differ from COLUMNS')
        return bag(cursor.fetchall())

def normdb(schema, data):
    with sqlite3.connect(':memory:') as conn:
        conn.executescript(schema)
        tables=[r[0] for r in conn.execute("select name from sqlite_schema where type='table' and name not like 'sqlite_%'")]
        fill(conn,data,tables)
        return {name:list(conn.execute('SELECT * FROM "'+name.replace('"','""')+'"')) for name in tables}

def run(command, payload, cpu):
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(cpu,cpu+1))
        os.setgroups([])
        os.setgid(65534); os.setuid(65534)
    with tempfile.TemporaryDirectory() as tmp:
        os.chown(tmp,65534,65534)
        proc=subprocess.run([command],input=dump(payload).encode(),capture_output=True,cwd=tmp,
            env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':tmp,'LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'},
            preexec_fn=limits,timeout=180)
        if proc.returncode:
            raise ValueError('command failed: '+str(proc.returncode)+' '+proc.stderr.decode(errors='replace')[-600:])
        return json.loads(proc.stdout)

def roundtrip(model, ctx, obs, ans):
    return bool(model.valid(ctx,ans)) and dump(model.encode(ctx,ans))==dump(obs)
