import json,collections
from feat import table
rows=table()
t=collections.defaultdict(collections.Counter)
for r in rows:
    k=r['cls']
    t[k]['n']+=1
    for key in ('S','F','U','stS','stF'): t[k][key]+=r[key]
    if r['v0']: t[k]['v0'+r['v0']]+=1
    if r['judge'] is True: t[k]['jok']+=1
    elif r['judge'] is False: t[k]['jflag']+=1
    if r.get('judge2') is True: t[k]['j2ok']+=1
    elif r.get('judge2') is False: t[k]['j2flag']+=1
    if r['jfix']: t[k]['jfix']+=1
    if r['adm'] is True: t[k]['adm']+=1
    elif r['adm']=='stale': t[k]['adm_stale']+=1
    if r['qpass']: t[k]['qpass']+=1
for k,v in sorted(t.items()): print(k,dict(v))
