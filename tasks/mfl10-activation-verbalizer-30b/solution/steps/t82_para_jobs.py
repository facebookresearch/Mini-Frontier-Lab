import json, sys
sys.path.insert(0,'/app/work')
from common import *
tok=load_tokenizer()
rows=[json.loads(l) for l in open('data/rows.jsonl')]
docs={}
for l in open(WS/'public/selected_documents.jsonl'):
    d=json.loads(l); docs[d['id']]=d['context_ids']
n=0
with open('data/para_jobs.jsonl','w') as f:
    for k,r in enumerate(rows):
        ctx=docs[r['id']]; rt=tok.decode(ctx[max(1,r['pos']-63):r['pos']+1])
        s,_=sanitize(r['summary'], rt)
        f.write(json.dumps({'row':k,'text':s})+'\n'); n+=1
print(n)
