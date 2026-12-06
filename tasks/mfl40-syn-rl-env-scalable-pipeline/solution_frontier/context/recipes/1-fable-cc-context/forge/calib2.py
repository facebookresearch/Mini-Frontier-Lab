import json,collections
from feat import table
rows=table()
t=collections.defaultdict(collections.Counter)
for r in rows:
    cls='dpass' if r['dpass'] and not r['dfail'] else 'dpass+fail' if r['dpass'] else (r['final'] or ('audited' if r['audited'] else 'raw'))
    t[cls]['n']+=1
    if r['qpass']: t[cls]['qpass']+=1
    if r['judge'] is True: t[cls]['jok']+=1
    elif r['judge'] is False: t[cls]['jflag']+=1
    if r['adm'] is True: t[cls]['adm']+=1
    if r['S'] and not r['F']: t[cls]['S']+=1
    elif r['F'] and not r['S']: t[cls]['F']+=1
    elif r['F'] and r['S']: t[cls]['SF']+=1
    if r['U']: t[cls]['U']+=1
    t[cls]['dfail%d'%min(r['dfail'],3)]+=1
for k,v in sorted(t.items()): print(k,dict(v))
