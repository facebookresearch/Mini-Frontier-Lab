import json, random, sys
sys.path.insert(0,'/app/work')
from common import *
tok=load_tokenizer()
M=[]
for r in range(8): M+=json.load(open(f'/app/work/acts/pos_rank{r}.json'))
docs={json.loads(l)['id']:json.loads(l) for l in open(WS/'public/selected_documents.jsonl')}
rng=random.Random(0)
sample=rng.sample([m for m in M if m['pos']!=1023], 24)
with open('/app/work/acts/test_jobs.jsonl','w') as f:
    for m in sample:
        d=docs[m['id']]; ctx=tok.decode(d['context_ids'][1:m['pos']+1])
        f.write(json.dumps({'key':f"{m['id']}:{m['pos']}", 'context':ctx})+'\n')
print('ok')
