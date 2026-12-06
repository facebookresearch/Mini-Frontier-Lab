import json, sys
sys.path.insert(0,'/app/work')
from common import *
tok=load_tokenizer()
rows=[json.loads(l) for l in open('data/rows.jsonl')]
docs={}
for l in open(WS/'public/selected_documents.jsonl'):
    d=json.loads(l); docs[d['id']]=d['context_ids']
for r in rows:
    ctx=docs[r['id']]; rt=tok.decode(ctx[max(1,r['pos']-63):r['pos']+1])
    s,f=sanitize(r['summary'], rt); r['copy']=f
with open('data/rows.jsonl','w') as f:
    for r in rows: f.write(json.dumps(r)+'\n')
import collections
print(collections.Counter((r['source'], r['copy']<=0.25) for r in rows))
