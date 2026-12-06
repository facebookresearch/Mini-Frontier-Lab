"""Reserve 16 of dev_collect's 64 questions by site and hashed public ID, without using generations or ratings."""
from pathlib import Path
from functools import lru_cache
import collections,hashlib,json
def key(s):return hashlib.sha256(('muse-sealed-site-sample-731811|'+s).encode()).hexdigest()
@lru_cache(maxsize=1)
def ids():
    f=Path('/app/dev/dev_collect.jsonl')
    with f.open() as src:rs=[json.loads(l) for l in src if l.strip()]
    bins=collections.defaultdict(list)
    for r in rs:bins[r['source_id'].split(':')[1]].append(r['source_id'])
    assert len(rs)==64
    n={s:len(ls)//4 for s,ls in bins.items()}
    order=sorted(bins,key=lambda s:(-(len(bins[s])%4),key(s)))
    for s in order[:16-sum(n.values())]:n[s]+=1
    picked=frozenset(q for s,ls in bins.items() for q in sorted(ls,key=key)[:n[s]])
    assert len(picked)==16
    return picked
def confirmation_job(i):return i.startswith('zyv_') and '_cf_' in i and i.endswith('q')
if __name__=='__main__':
    print(json.dumps(sorted(ids()),indent=2))
