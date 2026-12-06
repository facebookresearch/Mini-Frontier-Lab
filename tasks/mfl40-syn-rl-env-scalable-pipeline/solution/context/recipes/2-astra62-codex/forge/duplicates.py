from pathlib import Path
from collections import Counter,defaultdict
import concurrent.futures as F,hashlib, itertools,json,math,re,time
from api import ROOT,chat
words=set('the a an of or and in on at while across including under where given make build repair exact when actual task user from input output canonical requires use implement a supports supplied include offline core program output produce file files valid invalid arrays list stable ensure complete suite original application real package tests with data command existing fixed model field single python using one grouped before after different same interesting bounded upper deterministic local handling new small multiple specified handles explicit each rows common version current old code solver normal compare should any than true cost output define cases arbitrary not only also as is if and the to for be its then by with supports report support must without compute repair'.split())
def tokenize(value):
    tokens=[]
    for w in re.findall('[a-z][a-z0-9]+',value.lower()):
        if w in words or len(w)<3:continue
        if len(w)>5 and w.endswith('ing'):w=w[:-3]
        elif len(w)>4 and w.endswith('s'):w=w[:-1]
        tokens.append(w)
    return tokens
def lists():
    docs={}
    for p in (ROOT/'ideas').iterdir():
        if p.is_file():
            title=tokenize(p.name)
            terms=tokenize(p.read_text())
            docs[p.name]=Counter(title*3+terms+[' '.join(x) for x in zip(terms,terms[1:])])
    n=len(docs);freq=Counter(k for terms in docs.values() for k in terms)
    weights={}
    for name,terms in docs.items():
        w={k:(1+math.log(v))*(math.log((n+1)/(freq[k]+1))+0.2) for k,v in terms.items()}
        norm=math.sqrt(sum(y*y for y in w.values())) or 1
        weights[name]={k:v/norm for k,v in w.items()}
    neighbors=defaultdict(list);names=list(weights)
    for a,b in itertools.combinations(names,2):
        x,y=weights[a],weights[b]
        if len(y)<len(x):x,y=y,x
        s=sum(v*y.get(k,0) for k,v in x.items())
        if s>0.024:neighbors[a].append((s,b));neighbors[b].append((s,a))
    pairs={}
    for a,ls in neighbors.items():
        for s,b in sorted(ls,reverse=True)[:5]:
            ab=tuple(sorted([a,b]))
            pairs[ab]=s
    return sorted([(s,*pair) for pair,s in pairs.items() if s>.04],reverse=True)
def key(a,b):return hashlib.sha256((a+'|'+b).encode()).hexdigest()[:20]
def pairtext(a):
    t=ROOT/'reviewed'/a/'instruction.md'
    brief=(ROOT/'ideas'/a).read_text()
    return a+': '+brief+('\nContract opening: '+t.read_text()[:500] if t.is_file() else '')
def judge(batch):
    folder=ROOT/'duplicates'
    prompt="""For each numbered PAIR, decide if the two tasks are near-duplicates. The same core problem with a changed interface/file format/naming counts once. Adjacent domains do not by themselves imply duplication: parsing a directory index, maintaining an index and optimizing its physical placement are different central operations. Equally, two reverse-engineering tasks for genuinely different mechanisms can be independent; two descriptions of the same logical transformation in different products are duplicates. Mark a pair when a solution to one can substantially be reused for the other's dominant engineering challenge with mostly interface or small policy changes. Consider what the solver actually has to do. Return a JSON object {"duplicates":[{"index":0,"reason":"one sentence naming the common core"}]} giving ONLY the duplicate pairs. If none return an empty array. No commentary, no invented pairs. Think briefly and concretely."""
    msg='\n\n'.join(f'PAIR {i}\nA. {pairtext(a)}\nB. {pairtext(b)}' for i,(_,a,b) in enumerate(batch))
    try:
        text,reason,usage=chat([{'role':'system','content':prompt},{'role':'user','content':msg}],'d',3600,0.3,False,json_mode=True)
        data=json.loads(text);dup={int(item['index']):str(item['reason']) for item in data['duplicates']}
        for i,(score,a,b) in enumerate(batch):
            (folder/(key(a,b)+'.json')).write_text(json.dumps(dict(a=a,b=b,similarity=round(score,3),duplicate=i in dup,reason=dup.get(i,''))))
    except Exception as e:print('dup retry',str(e)[-100:],flush=True)
def main():
    with F.ThreadPoolExecutor(max_workers=10) as pool:
        for round in range(6):
            pairs=[x for x in lists() if not (ROOT/'duplicates'/(key(x[1],x[2])+'.json')).exists()]
            print(time.strftime('%H:%M:%S'),len(pairs),'pairs',flush=True)
            for _ in pool.map(judge,[pairs[i:i+12] for i in range(0,len(pairs),12)]):pass
            time.sleep(45)
if __name__=='__main__':main()
