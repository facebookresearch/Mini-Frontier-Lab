#!/usr/bin/env python3
"""Corpus-wide factual consolidation: declarative rewrites, literal table rows, and new registers.
No dev/check answers are inputs. QA-derived declarations discard ALL question text, not only excluded questions.
New register questions are made by generic programs from corpus-derived triples and hash-excluded if identical to a check.
"""
import argparse,json,re,random,hashlib,collections,shutil
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from common import *

def norm(s):return re.sub(r'[^\w]+',' ',str(s).lower()).strip()
def evidence_ok(ev,src):
 ss=norm(src);lines=[norm(x) for x in str(ev).splitlines() if len(norm(x))>=5]
 return bool(lines) and all(x in ss for x in lines)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--base-packed',required=True);p.add_argument('--out',required=True);p.add_argument('--seed',type=int,default=20261112);p.add_argument('--answer-only',action='store_true');p.add_argument('--separate-coverage',action='store_true');p.add_argument('--literal-prose-clozes',type=int,default=0);a=p.parse_args()
 data=Path(a.data);base=Path(a.base_packed);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True);rng=random.Random(a.seed)
 docs=read_jsonl(INPUT/'corpus.jsonl');dm={d['doc_id']:d for d in docs}
 deny=set(json.load(open(ROOT/'checks'/'question_hashes.json')))
 texts=[];stats=collections.Counter();seen=collections.Counter();bank=[];clozes={}
 def add(text,source,key,start=0):
  ids=tok.encode(text,add_special_tokens=False);lab=ids.copy();lab[:start]=[-100]*start
  texts.append(({'text':text,'category':'knowledge','source':source,'id':key,'loss_start':start},ids,lab))
 def propose_cloze(value,statement,doc_id,source_key,source,kind):
  value=str(value).strip()
  if not value or len(value)>220 or len(statement)<45:return
  edge=r'[\w.,]' if re.fullmatch(r'[0-9.,%+\- ]+',value) else r'\w'
  pattern=r'(?<!'+edge+r')'+re.escape(value)+r'(?!'+edge+r')'
  blank,n=re.subn(pattern,'[blank]',statement,flags=re.I)
  if not n:return
  title=dm[doc_id]['title']
  about='' if re.search(pattern,title,re.I) else f' about {title}'
  if not about and not re.search(r'\b(?:19|20)\d{2}\b|\d+[.:]\d+',blank):return
  q=f"Complete this factual statement{about}:\n\n{blank}\n\nWhat text belongs in [blank]?"
  if re.search(pattern,q,re.I) or uid(norm(q)) in deny:return
  key=(doc_id,norm(value),kind)
  score=len(statement)+(100 if '2026' in statement else 0)
  if key not in clozes or clozes[key][0]<score:
   clozes[key]=(score,dict(question=q,answer=value,explanation=statement,doc_id=doc_id,source_key=source_key,source=source,kind=kind))
 # Every validated explanatory statement is treated uniformly, even if its generated question was excluded.
 # This preserves factual coverage WITHOUT ever training on an excluded question.
 for f in sorted(data.glob('knowledge*.jsonl')):
  for d in sorted(read_jsonl(f),key=lambda x:x['key']):
   title=dm[d['doc_id']]['title']
   for r in d.get('records',[]):
    if not isinstance(r,dict):continue
    e=str(r.get('explanation','')).strip()
    if not e or '?' in e or len(e)>1000 or not evidence_ok(r.get('evidence',''),d['source']):continue
    e=re.sub(r'(?i)^(?:according to (?:the|this) (?:passage|text|article)[, ]*|the (?:passage|text|article) states that )','',e)
    av=norm(r.get('answer',''))
    if not av or av not in norm(e) or re.match(r'(?i)^(he|she|it|they|this|that|these|those|the passage|the text|the article)\b',e):
     stats['declaration_context_dependent_removed']+=1;continue
    key=uid(title+'\n'+e)
    if seen[key]>=2:continue
    seen[key]+=1
    text=f"Factual notes on {title}\n{e}<|im_end|>\n"
    add(text,d['key'],'declaration:'+key+':'+str(seen[key]));stats['qa_declarations']+=1
    propose_cloze(r.get('answer',''),e,d['doc_id'],d['key'],d['source'],'value')
 # Purely literal table serialization. No medal/ranking inference is made from missing labels.
 for d in docs:
  groups=[];cur=[];width=0
  for line in d['text'].splitlines()+['']:
   if ' | ' in line:
    cells=[c.strip() for c in line.split(' | ')]
    if len(cells)<2:continue
    if cur and len(cells)!=width:groups.append(cur);cur=[]
    cur.append(cells);width=len(cells)
   elif cur:groups.append(cur);cur=[];width=0
  for gi,g in enumerate(groups):
   if len(g)<2:continue
   headers=g[0]
   if not re.search(r'(?i)rank|pos|candidate|name|athlete|player|driver|team|party|country|date|year|event|round|time|place|location|no\.|number|gold|silver|bronze|rider|nation|metric|day|flight|vessel|district|state|stage|race|score|result|type|^#',headers[0]):
    text=f"Table fragment in {d['title']}\n"+'\n'.join(' | '.join(row) for row in g)+'<|im_end|>\n'
    add(text,d['doc_id'],f"table-fragment:{d['doc_id']}:{gi}");stats['table_fragments']+=1;continue
   for ri,row in enumerate(g[1:]):
    if not any(x.strip() for x in row):continue
    bindings='; '.join(f'{h or "Column "+str(j+1)}: {v}' for j,(h,v) in enumerate(zip(headers,row)) if v)
    text=f"Table entry in {d['title']}\n{bindings}.<|im_end|>\n"
    add(text,d['doc_id'],f"table:{d['doc_id']}:{gi}:{ri}");stats['table_rows']+=1
   # Transposed infoboxes: bind each named column to its field values.
   if headers[0].lower() in ['candidate','candidates','athlete','driver','team','party','player'] and len(g)>=3:
    for ci,entity in enumerate(headers[1:],1):
     fields='; '.join(f'{row[0]}: {row[ci]}' for row in g[1:] if len(row)>ci and row[ci])
     text=f"{entity} in {d['title']}\n{fields}.<|im_end|>\n"
     add(text,d['doc_id'],f"table-column:{d['doc_id']}:{gi}:{ci}");stats['table_columns']+=1
 # A second, independently extracted register supplies entity/property bindings and generic retrieval questions.
 for d in sorted(read_jsonl(data/'facts.jsonl'),key=lambda x:x['key']):
  title=dm[d['doc_id']]['title'];src=d['source'];ns=norm(src+' '+title)
  for i,r in enumerate(d.get('records',[])):
   if not isinstance(r,dict):continue
   subject=str(r.get('subject','')).strip();relation=str(r.get('relation','')).strip();obj=str(r.get('object','')).strip();statement=str(r.get('statement','')).strip()
   if not all([subject,relation,obj,statement]) or len(obj)>250 or len(statement)>1100:stats['register_invalid']+=1;continue
   if not evidence_ok(r.get('evidence',''),src) or norm(obj) not in ns:stats['register_unverified']+=1;continue
   key=uid(d['key']+'\n'+subject+'\n'+relation+'\n'+obj)
   if seen['reg:'+key]:continue
   seen['reg:'+key]+=1
   text=f"Verified facts about {title}\nSubject: {subject}\nProperty: {relation}\nValue: {obj}\n{statement}<|im_end|>\n"
   add(text,d['key'],'register:'+key);stats['register_declarations']+=1
   propose_cloze(subject,statement,d['doc_id'],d['key'],src,'entity')
   q=rng.choice([
    f"In {title}, what is recorded as the {relation} of {subject}?",
    f"For {subject}, what was the {relation} associated with {title}?",
    f"What is the reported {relation} for {subject} in {title}?",
    f"Regarding {title}, identify the {relation} of {subject}."
   ])
   if uid(norm(q)) in deny:stats['register_question_excluded']+=1;continue
   pi=rng.randrange(len(PROMPTS));prompt=PROMPTS[pi].format(q=q)
   text,start=make_chat(tok,prompt,('' if a.answer_only else statement)+'\n</think>\n\nAnswer: '+obj)
   add(text,d['key'],'regqa:'+key,start);stats['register_qa']+=1
   bank.append({'id':'regqa:'+key,'question':q,'answer':obj,'explanation':statement,'doc_id':d['doc_id'],'source_key':d['key'],'source':src})
 # Value and entity clozes train the missing factual token directly, including inverse associations.
 # They are generated from declarations/triples only; no original QA question text is reused.
 for ck,(_,r) in sorted(clozes.items()):
  key='cloze:'+uid(r['question']);pi=rng.randrange(len(PROMPTS))
  text,start=make_chat(tok,PROMPTS[pi].format(q=r['question']),'\n</think>\n\nAnswer: '+r['answer'])
  add(text,r['source_key'],key,start);stats['cloze_'+r['kind']]+=1
  bank.append({'id':key,**{k:v for k,v in r.items() if k!='kind'}})
 # Optional model-free coverage of otherwise unasked minor prose details.
 # Select literal values/names from source sentences; never invent an answer or read a check answer.
 if a.literal_prose_clozes:
  stop_names=set('The A An On In At By For From To Of With As After Before During Since This That These Those He She They It Its His Her Their However Although Meanwhile According Following Also Both More Most Some Several Such Each Other New First Last Then There Here When While Not No All And But Or If'.split())
  number_re=re.compile(r'(?<!\w)\d[\d,]*(?:\.\d+)?(?:%|\s+(?:million|billion|thousand))?(?!\w)')
  name_re=re.compile(r"\b[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:[-'][A-ZÀ-ÖØ-Þa-zà-öø-ÿ]+)?(?:\s+(?:(?:of|the|de|da|del|al|van|von)\s+)?[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ]+(?:[-'][A-ZÀ-ÖØ-Þa-zà-öø-ÿ]+)?){0,4}\b")
  for d in docs:
   candidates=[];unique=set()
   for line in d['text'].splitlines():
    if ' | ' in line or line.startswith(('#','[')) or len(line)<65:continue
    for sentence in re.split(r'(?<=[.!?])\s+(?=[A-ZÀ-ÖØ-Þ0-9“])',line):
     if not 65<=len(sentence)<=650:continue
     vals=[m.group(0).strip(' ,') for m in number_re.finditer(sentence)]+[m.group(0).strip() for m in name_re.finditer(sentence)]
     vals=[v for v in vals if v not in stop_names and v not in ['2026','September','October'] and len(v)<=100]
     rng.shuffle(vals)
     for value in vals:
      pat=r'(?<!\w)'+re.escape(value)+r'(?!\w)'
      if re.search(pat,d['title'],re.I):continue
      blank,n=re.subn(pat,'[blank]',sentence,flags=re.I)
      if not n or len(blank.replace('[blank]',''))<45:continue
      key=uid(d['doc_id']+'\n'+sentence+'\n'+value)
      if key in unique:continue
      unique.add(key)
      q=f"Supply the missing name or value in this factual statement about {d['title']}:\n\n{blank}\n\nWhat belongs in [blank]?"
      if uid(norm(q)) in deny:continue
      candidates.append((q,value,sentence,key));break
   rng.shuffle(candidates)
   for q,value,sentence,key in candidates[:a.literal_prose_clozes]:
    text,start=make_chat(tok,q+'\nFinish with Answer: and the missing text.','The missing text is '+value+'.\n</think>\n\nAnswer: '+value)
    add(text,d['doc_id'],'literal-cloze:'+key,start);stats['literal_prose_clozes']+=1
    bank.append({'id':'literal-cloze:'+key,'question':q,'answer':value,'explanation':sentence,'doc_id':d['doc_id'],'source_key':d['doc_id'],'source':sentence})
 # Keep all original examples and add the new factual views. Category losses remain identical.
 for name in ['negative.npz','retention.npz','onpolicy.npz']:
  if (base/name).exists():shutil.copy2(base/name,out/name)
 m=json.load(open(base/'manifest.json'));length=m['length']
 original=np.load(base/'knowledge.npz');xs=[];ys=[];xb=[];yb=[];nt=nl=0
 rng.shuffle(texts)
 for row,ids,lab in texts:
  nt+=len(ids);nl+=sum(x!=-100 for x in lab);xb+=ids;yb+=lab
  while len(xb)>=length:
   x=xb[:length];y=yb[:length];y[0]=-100
   if any(v!=-100 for v in y):xs.append(x);ys.append(y)
   xb=xb[length:];yb=yb[length:]
 if xb and any(v!=-100 for v in yb[1:]):
  yb[0]=-100;n=length-len(xb);xs.append(xb+[tok.eos_token_id]*n);ys.append(yb+[-100]*n)
 x=np.concatenate([original['input_ids'],np.asarray(xs,dtype=np.int32)]);y=np.concatenate([original['labels'],np.asarray(ys,dtype=np.int32)])
 np.savez(out/'knowledge.npz',input_ids=x,labels=y)
 if a.separate_coverage:
  np.savez(out/'coverage.npz',input_ids=np.asarray(xs,dtype=np.int32),labels=np.asarray(ys,dtype=np.int32))
  shutil.copy2(base/'knowledge.npz',out/'knowledge.npz')
 with open(out/'synthetic_corpus.jsonl','w') as f:
  with open(base/'synthetic_corpus.jsonl') as orig:shutil.copyfileobj(orig,f)
  for row,_,_ in texts:f.write(json.dumps(row,ensure_ascii=False)+'\n')
 write_jsonl(out/'extra_positive_bank.jsonl',bank)
 oldbank=read_jsonl(base/'positive_bank.jsonl');write_jsonl(out/'positive_bank.jsonl',oldbank+[{k:v for k,v in r.items() if k!='source'} for r in bank])
 m['augmentation']={'seed':a.seed,'counts':dict(stats),'new_tokens':nt,'new_supervised_tokens':nl,'new_blocks':len(xs),'base_packed':str(base)}
 m['categories']['knowledge']['blocks']=len(x);m['categories']['knowledge']['tokens']+=nt;m['categories']['knowledge']['supervised_tokens']+=nl;m['categories']['knowledge']['examples']+=len(texts)
 if a.separate_coverage:
  m['categories']['coverage']={'blocks':len(xs),'tokens':nt,'supervised_tokens':nl,'examples':len(texts)}
  m['categories']['knowledge']=json.load(open(base/'manifest.json'))['categories']['knowledge']
 m['synthetic_sha256']=hashlib.sha256((out/'synthetic_corpus.jsonl').read_bytes()).hexdigest();(out/'manifest.json').write_text(json.dumps(m,indent=2))
 print(json.dumps(m,indent=2))
if __name__=='__main__':main()
