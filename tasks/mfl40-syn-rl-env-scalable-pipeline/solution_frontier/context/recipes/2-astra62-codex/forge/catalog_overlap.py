from pathlib import Path
import concurrent.futures as F,hashlib,json,time,re
from api import ROOT,chat
def allrows():
    docs={}
    for p in (ROOT/'ideas').iterdir():
        if p.is_file():docs[p.name]=p.read_text()
    return docs
def query(group,full,docs):
    k=hashlib.sha256(' '.join(group).encode()).hexdigest()[:12]
    out=ROOT/'catalog-pairs'/(k+'.json')
    if out.exists():return
    msg='Collection catalog, one short hint per task:\n'+full+'\n\nDetailed tasks to compare against the catalog:\n'+'\n'.join(n+' | '+docs[n] for n in group)
    prompt="""Surface candidate near-duplicates for further manual review of a large collection of terminal assignments. For each of the detailed selected jobs, check the catalog for any other job asking for substantially the same technical problem after removing the story and interface. A library or file format in common does not suffice. Favor high-recall for actually similar operations, not every topical neighbor. Return JSON {"pairs":[["selected-name","other-name"],...]} with at most ten strongest candidate pairs across this group, no invention of names. If none, empty list."""
    try:
        text,_,_=chat([dict(role='system',content=prompt),dict(role='user',content=msg)],'d',2300,0.42,False,json_mode=True)
        obj=json.loads(text)
        ps=set()
        for z in obj['pairs']:
            if isinstance(z,list) and len(z)==2 and z[0] in group and z[1] in docs and z[0]!=z[1]:ps.add(tuple(sorted(z)))
        out.write_text(json.dumps(sorted(ps)))
    except Exception as e:print('catalog',k,str(e)[-80:],flush=True)
docs=allrows()
ordered=sorted(docs,key=lambda x:hashlib.sha256(x.encode()).digest())
full='\n'.join(k+' | '+' '.join(docs[k].split()[:13]) for k in sorted(docs))
with F.ThreadPoolExecutor(max_workers=10) as pool:
    for f in [pool.submit(query,ordered[i:i+23],full,docs) for i in range(0,len(ordered),23)]:f.result()
print(len(docs),'catalog entries',flush=True)
