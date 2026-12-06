import json, sys
sys.path.insert(0,'/app/work')
from common import *
tok=load_tokenizer()
M=[]
for r in range(8): M+=json.load(open(f'/app/work/acts/pos_rank{r}.json'))
docs={}
for l in open(WS/'public/selected_documents.jsonl'):
    d=json.loads(l); docs[d['id']]=d
have=set(json.loads(l)['id'] for l in open(WS/'training/training_rows.jsonl'))
n=0
with open('/app/work/acts/teacher_jobs.jsonl','w') as f:
    for m in M:
        if m['pos']==1023 and m['id'] in have: continue
        d=docs[m['id']]; ctx=tok.decode(d['context_ids'][1:m['pos']+1])
        f.write(json.dumps({'key':f"{m['id']}:{m['pos']}", 'context':ctx, 'split':m['split']})+'\n'); n+=1
print(n)
