#!/usr/bin/env python3
"""Program-authored multi-constraint instructions on approved Dolly topics; base-generated targets.
Independent of IFBench prompts/verifiers. Only own elementary validators are used here.
"""
import argparse,asyncio,json,re,random,sys,time
from pathlib import Path
from common import *
sys.path.insert(0,str(INPUT));import serve

def words(s):return re.findall(r"\b[\w]+(?:[-'][\w]+)*\b",s)
def valid(s,k):
 s=s.strip()
 try:
  if k==0:
   lines=s.splitlines();return len(lines)==4 and all(re.match(rf'^{i+1}\. ',x) and 6<=len(words(x.split('. ',1)[1]))<=10 for i,x in enumerate(lines))
  if k==1:
   d=json.loads(s);return isinstance(d,dict) and set(d)=={'summary','reasons'} and isinstance(d['summary'],str) and len(words(d['summary']))==10 and isinstance(d['reasons'],list) and len(d['reasons'])==3 and all(isinstance(x,str) and len(words(x))==6 for x in d['reasons'])
  if k==2:
   lines=s.splitlines();return len(lines)==4 and all(x.startswith(('A: ' if i%2==0 else 'B: ')) and len(words(x[3:]))==8 for i,x in enumerate(lines))
  if k==3:
   ps=[x for x in re.split(r'\n\s*\n',s) if x.strip()];return len(ps)==3 and 60<=len(words(s))<=90 and s.endswith('That is the key point.')
  if k==4:
   import csv,io
   rows=list(csv.reader(io.StringIO(s)));return len(rows)==4 and rows[0]==['point','detail'] and all(len(x)==2 and all(len(words(v))<=5 for v in x) for x in rows[1:])
  if k==5:return s==s.lower() and not re.search(r'\d',s) and 25<=len(words(s))<=35 and words(s).count('focus')==2
  if k==6:
   d=json.loads(s);return isinstance(d,list) and len(d)==3 and all(isinstance(x,dict) and set(x)=={'point','explanation'} and isinstance(x['point'],str) and isinstance(x['explanation'],str) and len(words(x['point']))==3 and len(words(x['explanation']))==9 for x in d)
  if k==7:
   lines=[x for x in s.splitlines() if x.strip()];return len(lines)==6 and all(x.startswith('- ') and 7<=len(words(x))<=11 for x in lines) and all(';' not in x for x in lines)
 except Exception:return False
 return False

def jobs(n):
 dolly=read_jsonl(INPUT/'dolly15k.jsonl');ids=json.load(open(INPUT/'dolly_retention_keep_ids.json'))['keep_ids'];rng=random.Random(918721);rng.shuffle(ids)
 constraints=[
  'Use exactly four numbered lines, starting with 1. through 4. Each line must contain between six and ten words after its number. No heading, introduction, or closing text.',
  'Return only a JSON object with exactly the keys "summary" and "reasons". The summary must be a string of exactly ten words. Reasons must be an array of exactly three strings, each exactly six words. No Markdown fences.',
  'Present the answer as a four-line dialogue, labelled A:, B:, A:, B: in that order. After each label put exactly eight words. Output no heading or other text.',
  'Write exactly three paragraphs and between sixty and ninety words in total. End the final paragraph with this exact sentence: That is the key point. Do not use bullet points or headings.',
  'Respond only in CSV: the first line must be point,detail followed by exactly three data rows. Every cell in a data row may contain at most five words. Use normal CSV quoting if needed; do not use Markdown fences.',
  'Use between twenty-five and thirty-five words. Write only lowercase letters and ordinary punctuation, with no digits. Include the word focus exactly twice. Do not add a title.',
  'Output only a JSON array of exactly three objects, each with exactly the string keys "point" and "explanation". Each point must contain exactly three words, and each explanation exactly nine words. No Markdown fences or other text.',
  'Answer in exactly six bullet lines beginning with a hyphen and a space. Each bullet must have between seven and eleven words. Do not use semicolons, a heading, or introductory or closing text.'
 ]
 out=[]
 for i,id in enumerate(ids[:n]):
  d=dolly[int(id.rsplit('row',1)[1])];k=i%len(constraints)
  topic=d['instruction']+('\n\nReference material:\n'+d['context'] if d.get('context') else '')
  prompt='Address the following topic. You may reorganize the answer to fit the requested format.\n\n'+topic+'\n\nMandatory response format:\n'+constraints[k]
  out.append({'key':'advanced_if:'+id+':'+str(k),'prompt':prompt,'source_id':id,'constraint':k,'seed':918721+i})
 return out

async def main(a):
 st=json.load(open(serve.STATE))
 if Path(st['model']).resolve()!=Path(BASE).resolve():raise RuntimeError('Advanced retention targets require the untouched provided model.')
 out=Path(a.out);raw=out.with_suffix('.requests.jsonl');done={r['key'] for r in read_jsonl(raw)} if raw.exists() else set();todo=[j for j in jobs(a.n) if j['key'] not in done];cnt=0;t=time.time()
 async with serve.Client(concurrency=96) as cl:
  async def one(j):
   nonlocal cnt
   o=(await cl.chat([{'role':'user','content':j['prompt']}],n=1,max_tokens=12000,temperature=.7,top_p=.95,top_k=20,seed=j['seed'],chat_template_kwargs={}))[0]
   content=o.get('content','');ok=o.get('finish')=='stop' and '</think>' in content and valid(content.rsplit('</think>',1)[-1],j['constraint'])
   row={**j,'output':o,'accepted':ok,'generator_model':BASE,'effort':None,'kind':'advanced_instruction_retention','thinking':True}
   with raw.open('a') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n')
   cnt+=1
   if cnt%40==0:print('advanced instructions',cnt,len(todo),'seconds',round(time.time()-t),flush=True)
  await asyncio.gather(*(one(j) for j in todo))
 accepted=[r for r in read_jsonl(raw) if r['accepted']]
 write_jsonl(out,accepted);print('advanced retention accepted',len(accepted),'of',len(read_jsonl(raw)),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--n',type=int,default=256);a=p.parse_args();asyncio.run(main(a))
