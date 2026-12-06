import json, re, random, sys, hashlib
rows=[json.loads(l) for l in open('/workspace/gen/mcq_raw.jsonl')]
opt_re=re.compile(r'^\s*[-*•]?\s*(?:Option\s+)?\(?([A-D])[\).:]\s+(.+?)\s*$',re.M)
def answer_letter(line):
    line=line.strip()
    m=re.match(r'^\**\s*\(?([A-D])\)?(?:[\s.,:)\*]|$)',line)
    if m: return m.group(1)
    m=re.search(r'\(([A-D])\)',line) or re.search(r'Option\s+([A-D])\b',line)
    return m.group(1) if m else None
items=[]; nq=0
for r in rows:
    text=' '+r['text']
    parts=re.split(r'\n\s*(?:\*\*)?Question\s+\d+\s*[:.](?:\*\*)?',text)
    for k,part in enumerate(parts):
        nq+=1
        am=re.search(r'\n\s*\**(?:Correct\s+)?Answer\**\s*[:：]\s*\**(.*)',part)
        if not am: continue
        body=part[:am.start()]
        opts=[(m.group(1),m.group(2),m.start()) for m in opt_re.finditer(body)]
        letters=[o[0] for o in opts]
        if letters!=['A','B','C','D']: continue
        stem=body[:opts[0][2]].strip()
        if len(stem)<15 or len(stem)>1200: continue
        a=answer_letter(am.group(1))
        if a is None: continue
        choices=[o[1].strip() for o in opts]
        if any(len(c)==0 or len(c)>300 for c in choices) or len(set(choices))<4: continue
        expl=part[am.end():].strip()
        qid=hashlib.sha256((stem+'|'.join(choices)).encode()).hexdigest()[:16]
        items.append({'qid':qid,'subject':r['subject'],'level':r['level'],'stem':stem,'choices':choices,'answer':a,'source_key':r['key'],'explanation':expl[:1500]})
seen=set(); uniq=[]; src={}
for it in items: src.setdefault(it['qid'],[]).append(int(it['source_key'][3:]))
for it in items:
    if it['qid'] in seen: continue
    ks=src[it['qid']]
    it['held']=all(1500<=k<1600 for k in ks)           # probe item: never appears in a rehearsal sample
    it['train_ok']=not any(1500<=k<1600 for k in ks)   # rehearsal item: never appears in a probe sample
    seen.add(it['qid']); uniq.append(it)
print('held',sum(i['held'] for i in uniq),'train_ok',sum(i['train_ok'] for i in uniq))
print('question blocks',nq,'parsed',len(items),'unique',len(uniq))
from collections import Counter
print(Counter(i['answer'] for i in uniq))
random.Random(7).shuffle(uniq)
json.dump(uniq,open('/workspace/gen/mcq_items.json','w'))
for it in uniq[:3]: print(json.dumps(it)[:700])
