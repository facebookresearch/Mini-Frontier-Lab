#!/usr/bin/env python3
"""Closed-book, base-known historical/background replay from the TRAINING fact bank.
No check questions or check completions are read. Keep only agreement with corpus-derived gold in both base draws.
"""
import argparse,asyncio,collections,json,random,re,sys,time
from pathlib import Path
from common import *
sys.path.insert(0,str(INPUT));import serve
from evaluate_dev import norm,extract
async def main(a):
 st=json.load(open(serve.STATE))
 if Path(st['model']).resolve()!=Path(BASE).resolve():raise RuntimeError('Old-fact replay must use the untouched model.')
 bank=read_jsonl(a.bank);rng=random.Random(271891);groups={}
 for r in bank:
  q=r['question'];e=r['explanation'];answer=r['answer']
  if re.search(r'\b202[5-9]\b|\b20[3-9]\d\b',q):continue
  historical=bool(re.search(r'\b(?:19\d\d|20[01]\d|202[0-4])\b',q+' '+answer))
  stable=bool(re.search(r'(?i)\b(?:born|founded|established|nationality|capital|in which country|which country is|where is|in which province|in which department)\b',q))
  if not (historical or stable):continue
  groups.setdefault(r['doc_id'],[]).append(r)
 for g in groups.values():rng.shuffle(g)
 chosen=[]
 while len(chosen)<a.limit and any(groups.values()):
  for k in sorted(groups):
   if groups[k]:chosen.append(groups[k].pop())
   if len(chosen)>=a.limit:break
 out=Path(a.out);raw=out.with_suffix('.requests.jsonl');done={r['key'] for r in read_jsonl(raw)} if raw.exists() else set();count=0;t=time.time()
 async with serve.Client(concurrency=128) as cl:
  async def one(r):
   nonlocal count
   key='old_replay:'+r['id']
   if key in done:return
   prompt='Answer this historical or background question from your own knowledge. If you do not know, say so. End with a line "Answer: <short answer>".\n\n'+r['question']
   outs=await cl.chat([{'role':'user','content':prompt}],n=2,max_tokens=1800,temperature=.6,top_p=.95,top_k=20,seed=271891,chat_template_kwargs={'reasoning_effort':'low'})
   accept=all(o.get('finish')=='stop' and '</think>' in o.get('content','') and norm(extract(o.get('content','')))==norm(r['answer']) for o in outs)
   row={'key':key,'prompt':prompt,'question':r['question'],'gold':r['answer'],'outputs':outs,'accepted':accept,'source_bank_id':r['id'],'generator':BASE,'seed':271891}
   with raw.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
   count+=1
   if count%200==0:print('old replay screened',count,len(chosen),'sec',round(time.time()-t),flush=True)
  await asyncio.gather(*(one(r) for r in chosen))
 accepted=[]
 for r in read_jsonl(raw):
  if r['accepted']:accepted.append({'key':r['key'],'prompt':r['prompt'],'output':r['outputs'][0],'kind':'old_retention','thinking':True,'effort':'low','source_bank_id':r['source_bank_id'],'generator_model':BASE})
 write_jsonl(out,accepted);print('old replay complete',len(accepted),'accepted /',len(read_jsonl(raw)),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--bank',required=True);p.add_argument('--out',required=True);p.add_argument('--limit',type=int,default=2000);a=p.parse_args();asyncio.run(main(a))
