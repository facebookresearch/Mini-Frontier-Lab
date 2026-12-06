"""Find potential duplicate cores using the actual accepted instructions, including revisions."""
from collections import Counter,defaultdict
import heapq
import json
import math
import re
import time
import traceback
from api import ROOT
from duplicates import tokenize

def closer():
    chosen=json.loads((ROOT/'selection'/'published.json').read_text())
    docs={}
    for row in chosen:
        name,k=row['name'],row['key']
        t=ROOT/'admissions'/row['receipt'].split('/admissions/')[1].split('/')[0]/'tasks'/name
        s=(t/'instruction.md').read_text()
        # Common author scaffolding is low signal. Weight concrete interface, operations and domain nouns.
        title=tokenize(name)
        body=tokenize(re.sub(r'/usr/local/bin/[\w-]+|/work/', ' ',s)[:20000])
        contract=ROOT/'contracts'/name/k/'report.json'
        obs=tokenize(json.loads(contract.read_text()).get('observable','')) if contract.exists() else []
        docs[name]=Counter(title*3+body+obs*2+[' '.join(z) for z in zip(body,body[1:])])
    idf=Counter(w for d in docs.values() for w in d)
    vec={};inv=defaultdict(list)
    for name,d in docs.items():
        weights={w:(1+math.log(q))*(math.log((len(docs)+1)/(idf[w]+1))**1.3) for w,q in d.items() if 1<idf[w]<=len(docs)*.32}
        norm=math.sqrt(sum(v*v for v in weights.values())) or 1
        vec[name]={w:v/norm for w,v in weights.items()}
        for w,v in vec[name].items():inv[w].append((name,v))
    scores={}
    for n,d in vec.items():
        s=Counter()
        for w,v in d.items():
            for m,u in inv[w]:
                if m>n:s[m]+=v*u
        for m,score in s.items():
            if score>.115:scores[n,m]=score
    top=defaultdict(list)
    for (n,m),s in scores.items():
        top[n].append((s,m));top[m].append((s,n))
    pairset=set()
    for n,ns in top.items():
        for s,m in heapq.nlargest(3,ns):
            if s>.18 or (s>.145 and len(ns)<3):
                pairset.add(tuple(sorted([n,m])))
    goal=ROOT/'catalog-pairs'/'actual-instruction-neighbors.json'
    old={tuple(z) for z in json.loads(goal.read_text())} if goal.exists() else set()
    if pairset-old:
        temp=goal.with_suffix('.next')
        temp.write_text(json.dumps(sorted(pairset|old)))
        temp.replace(goal)
        print(time.strftime('%H:%M:%S'),'added',len(pairset-old),'pairs for separate comparison',flush=True)
while True:
    try:closer()
    except Exception:print(traceback.format_exc()[-900:],flush=True)
    time.sleep(55)
