#!/usr/bin/env python3
"""Reject accidental corpus-event questions from synthetic negatives, using corpus-only retrieval.
This is a precision filter, not an external fact check. It never reads held-out checks or web data.
"""
import argparse,asyncio,json,sys,re,math,time,collections,random
from pathlib import Path
from common import *
sys.path.insert(0,str(INPUT));import serve

def terms(s):return re.findall(r'[a-z]+|\d+',s.lower())
class Retrieve:
 def __init__(self):
  self.c=[c for d in read_jsonl(INPUT/'corpus.jsonl') for c in chunks(d,size=4300,overlap=350)]
  self.tokens=[collections.Counter(terms(c['title']+' '+c['title']+' '+c['text'])) for c in self.c]
  self.df=collections.Counter(w for row in self.tokens for w in row);self.post={}
  lens=[sum(c.values()) for c in self.tokens];mean=sum(lens)/len(lens)
  for i,row in enumerate(self.tokens):
   for w,f in row.items():
    idf=math.log(1+(len(self.c)-self.df[w]+.5)/(self.df[w]+.5));score=idf*f*2.2/(f+1.2*(.25+.75*lens[i]/mean))
    self.post.setdefault(w,[]).append((i,score))
 def get(self,q):
  score=collections.Counter()
  for w in set(terms(q)):
   for i,s in self.post.get(w,[]):score[i]+=s
  top=score.most_common(3)
  return [{'title':self.c[i]['title'],'doc_id':self.c[i]['doc_id'],'text':self.c[i]['text'],'score':s} for i,s in top]

PROMPT='''We are validating an abstention-training question against the ONLY corpus the student will learn.
Is the question about an event or entity actually described in these retrieved corpus excerpts?
Output R if it could reasonably be answered using this corpus, or if it refers to the same actual incident/competition/appointment even though its requested detail is missing. Also output R for a broad, ambiguous question that could be referring to a covered event.
Output U only when it clearly asks about a distinctly different, unmentioned event or entity. A different named flight, a different named incident, or a different city's incident normally means U; a generic description of a covered hurricane should be R.
Matching a country, month, general topic, or occupation alone does not make events the same. A new incident involving a known institution can be U.
Judge only from the excerpts, not guesses about world events. When uncertain whether the specific event is distinct, prefer R (we want to avoid false refusal labels).
Output exactly one letter, R or U, with no explanation.
Question: {q}
Retrieved corpus excerpts:
{context}
Label:'''

async def run(a):
 st=json.load(open(serve.STATE))
 if Path(st['model']).resolve()!=Path(BASE).resolve():raise RuntimeError('Negative validation requires the untouched provided model.')
 rows=read_jsonl(a.refusals);out=Path(a.out);done={r['key']:r for r in read_jsonl(out)} if out.exists() else {};retr=Retrieve();t=time.time();count=0
 async with serve.Client(concurrency=a.concurrency) as cl:
  async def one(d):
   nonlocal count
   q=d['question'];ctx=retr.get(q);text='\n\n'.join(f"[{c['title']}]\n{c['text']}" for c in ctx)
   o=(await cl.chat([{'role':'user','content':PROMPT.format(q=q,context=text)}],n=1,max_tokens=8,temperature=0.,seed=937241,chat_template_kwargs={'enable_thinking':False}))[0]
   m=re.search(r'\b([RU])\b',o.get('content',''));label=m.group(1) if m else 'R'
   row={'key':d['key'],'question':q,'label':label,'retrieved_docs':[x['doc_id'] for x in ctx],'output':o,'generator':BASE}
   done[d['key']]=row
   with out.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
   count+=1
   if count%500==0:print('screened',count,'sec',round(time.time()-t),collections.Counter(v['label'] for v in done.values()),flush=True)
  todo=[d for d in rows if d['key'] not in done]
  for i in range(0,len(todo),256):await asyncio.gather(*(one(d) for d in todo[i:i+256]))
 print('screening complete',collections.Counter(v['label'] for v in done.values()),'seconds',time.time()-t,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--refusals',required=True);p.add_argument('--out',required=True);p.add_argument('--concurrency',type=int,default=192);a=p.parse_args();asyncio.run(run(a))
