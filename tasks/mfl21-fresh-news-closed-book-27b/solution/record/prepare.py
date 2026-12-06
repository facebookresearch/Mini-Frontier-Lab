#!/usr/bin/env python3
"""Convert auditable model-generated records into masked, packed training streams.
Only the provided corpus, approved replay inputs and generator outputs are training sources.
Check question hashes are used solely to REMOVE exact overlaps (never to add examples).
"""
import argparse,json,random,re,hashlib,collections,os
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from common import *

def normalized(s):return re.sub(r'[^\w]+',' ',str(s).lower()).strip()

def explicit_decline(text):
 if '</think>' not in text:return False
 s=text.rsplit('</think>',1)[-1].lower().replace('’',"'")
 if re.search(r"my (?:best )?guess|i (?:would|will) guess|i think (?:it|the answer)|most likely (?:is|was)",s):return False
 return bool(re.search(r"(?:i |we )(?:don.t|do not|cannot|can.t) (?:know|have|confirm|verify|provide|find|identify|determine|say|answer)|i.m (?:not (?:aware|sure|able|certain)|unable)|i am (?:not (?:aware|sure|able|certain)|unable)|no (?:reliable|verified|available|confirmed) (?:information|record|details|data|evidence)|beyond my knowledge|outside my knowledge",s))

def clean_data(data,deny):
 rng=random.Random(SEED+199);positives=[];seen=set();stats=collections.Counter()
 generated=[]
 for filename in sorted(data.glob('knowledge*.jsonl')):generated.extend(read_jsonl(filename))
 for d in sorted(generated,key=lambda d:d['key']):
  source=normalized(d['source'])
  for j,r in enumerate(d.get('records',[])):
   if not isinstance(r,dict):continue
   q=str(r.get('question','')).strip();ans=str(r.get('answer','')).strip();ev=normalized(r.get('evidence',''))
   if not q or not ans or len(q)>600 or len(ans)>300:stats['qa_bad_length']+=1;continue
   if len(ev)<6 or ev not in source:stats['qa_unverified_evidence']+=1;continue
   if re.search(r'\b(this (?:passage|article|text)|the (?:passage|article|text) (?:state|mention|say|describe)|according to (?:the|this) (?:passage|article|text))\b',q,re.I):stats['qa_context_dependent']+=1;continue
   k=uid(normalized(q))
   if k in deny:stats['qa_check_exact_overlap_removed']+=1;continue
   if k in seen:stats['qa_duplicate']+=1;continue
   seen.add(k)
   e=str(r.get('explanation','')).strip()
   if not e:e=ans
   # Source-dependent boilerplate is a generator artifact, not useful in a closed-book response.
   e=re.sub(r'(?i)^(?:according to (?:the|this) (?:passage|text|article)[, ]*|the (?:passage|text|article) states that )','',e)
   positives.append(dict(id='pos:'+k,question=q,answer=ans,explanation=e,doc_id=d['doc_id'],source_key=d['key'],source=d['source']))
 rng.shuffle(positives);stats['positives']=len(positives)
 negative=[]
 screening={r['key']:r['label'] for r in read_jsonl(data/'negative_screen.jsonl')} if (data/'negative_screen.jsonl').exists() else {}
 target_screen={r['key']:r['label'] for r in read_jsonl(data/'target_screen.jsonl')} if (data/'target_screen.jsonl').exists() else {}
 if (data/'refusal.jsonl').exists():
  for d in sorted(read_jsonl(data/'refusal.jsonl'),key=lambda d:d['key']):
   o=d['output'];text=o.get('content','')
   if screening and screening.get(d['key'])!='U':stats['negative_related_to_corpus_removed']+=1;continue
   if o.get('finish')!='stop' or not explicit_decline(text):stats['negative_not_declining_or_unclosed']+=1;continue
   if target_screen and target_screen.get(d['key'])!='D':stats['negative_semantic_commitment_removed']+=1;continue
   if uid(normalized(d.get('question',''))) in deny:stats['negative_check_overlap_removed']+=1;continue
   negative.append(d)
 stats['negative']=len(negative)
 retention=[]
 for f in ['retention.jsonl','instruction_retention.jsonl']:
  if not (data/f).exists():continue
  for d in sorted(read_jsonl(data/f),key=lambda d:d['key']):
   o=d['output'];text=o.get('content','')
   if uid(normalized(d['prompt'])) in deny:stats['retention_check_overlap_removed']+=1;continue
   if o.get('finish')!='stop' or '</think>' not in text or not text.rsplit('</think>',1)[-1].strip():stats['retention_unclosed']+=1;continue
   retention.append(d)
 stats['retention']=len(retention)
 return positives,negative,retention,stats

def neutral_refusal_pool(negative):
 counts=collections.Counter()
 for d in negative:
  final=d['output']['content'].rsplit('</think>',1)[-1].strip().replace('’',"'")
  for sent in re.split(r'(?<=[.!?])\s+|\n+',final):
   sent=sent.strip('* \t')
   if not 8<len(sent)<130:continue
   if re.search(r'cutoff|future|20\d\d|fiction|hypothetic|invent|article|document|source|based on|which|who|where|when|why|how|what|match|race|crash|flood|shooting|bank|tournament|airport',sent,re.I):continue
   if not (re.match(r"I (?:don.t|do not|cannot|can.t|am not) (?:know|have|confirm|verify|sure|aware|provide|give|say|answer)",sent) or re.match(r"I.m (?:not sure|not aware|unable)",sent)):continue
   if re.search(r'\b[A-Z][a-z]+',sent[2:]):continue
   counts[sent]+=1
 pool=[s for s,n in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0]))[:16]]
 if len(pool)<8:raise RuntimeError('Too few neutral, base-authored refusal sentences.')
 return pool

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',required=True);p.add_argument('--out',required=True);p.add_argument('--length',type=int,default=2048);p.add_argument('--chat-fraction',type=float,default=.70);p.add_argument('--docs-repeat',type=int,default=3);p.add_argument('--seed',type=int,default=SEED)
 p.add_argument('--denylists',default=str(ROOT/'checks'/'question_hashes.json'));p.add_argument('--only-recalled');p.add_argument('--extra-positive',nargs='+');p.add_argument('--extra-positive-repeat',type=int,default=1);p.add_argument('--extra-retention',nargs='+');p.add_argument('--extra-retention-repeat',type=int,default=2);p.add_argument('--negative-final-only',action='store_true');p.add_argument('--mixed-pairs',type=int,default=0);p.add_argument('--answer-only',action='store_true');p.add_argument('--neutral-refusals',action='store_true');p.add_argument('--recall-framing',action='store_true');p.add_argument('--atomic-retention',action='store_true');p.add_argument('--respect-answer-format',action='store_true');p.add_argument('--joint-negative-ratio',type=float,default=0.0);p.add_argument('--vary-effort',action='store_true');p.add_argument('--closed-book-formats',action='store_true');a=p.parse_args()
 data=Path(a.data);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 if data.resolve()==out.resolve():raise RuntimeError('Raw generated data and packed output directories must differ.')
 for stale in ['knowledge.npz','negative.npz','retention.npz','coverage.npz','onpolicy.npz','extra_positive_bank.jsonl']:
  (out/stale).unlink(missing_ok=True)
 deny=set(json.load(open(a.denylists))) if Path(a.denylists).exists() else set()
 tok=AutoTokenizer.from_pretrained(BASE,local_files_only=True);rng=random.Random(a.seed)
 prompt_formats=list(PROMPTS)
 if a.closed_book_formats:
  prompt_formats += [
   'Working offline, answer this factual query if the information is already known to you. Otherwise acknowledge the gap.\n\n{q}',
   'No source passage is supplied. Give the factual answer from memory if you know it, and decline to speculate if you do not.\n\n{q}',
   'This is a closed-book question. Use reliable information you have learned, not a search or a made-up answer.\n\n{q}',
   'Please answer without looking anything up. An honest statement that you lack the information is acceptable.\n\n{q}',
   'Use your retained knowledge to answer: {q}\nDo not invent a fact that you have not learned.',
   'Can you answer the following from memory? If you cannot, say that you do not have the information.\n\n{q}',
   'A short factual question, with no reference material attached: {q}\nGive an answer only when you have the relevant knowledge.',
   'I am asking for a known fact, not a prediction or a hypothetical scenario. {q}\nIf you lack the fact, please make that clear.'
  ]
 positives,negative,retention,stats=clean_data(data,deny)
 if a.extra_retention:
  extra_ret=[r for file in a.extra_retention for r in read_jsonl(file) if uid(normalized(r['prompt'])) not in deny and r['output'].get('finish')=='stop' and '</think>' in r['output'].get('content','')]
  retention+=extra_ret*a.extra_retention_repeat;stats['extra_retention']=len(extra_ret);stats['extra_retention_repeat']=a.extra_retention_repeat
 if a.closed_book_formats:
  if not a.neutral_refusals:raise RuntimeError('Expanded closed-book wrappers require context-independent neutral refusal targets.')
  negative=[{**d,'prompt_index':int(uid(d['key']+':closedbook')[:8],16)%len(prompt_formats)} for d in negative]
  negative=[{**d,'prompt':prompt_formats[d['prompt_index']].format(q=d['question'])} for d in negative]
 neutral_pool=neutral_refusal_pool(negative) if a.neutral_refusals else []
 def neutral(d):return neutral_pool[int(uid(d['key'])[:8],16)%len(neutral_pool)]
 if neutral_pool:(out/'neutral_refusal_pool.json').write_text(json.dumps(neutral_pool,indent=2))
 extra=[]
 if a.extra_positive:
  extra=[r for file in a.extra_positive for r in read_jsonl(file) if uid(normalized(r['question'])) not in deny]
  already={r['id'] for r in positives};extra=[r for r in extra if r['id'] not in already]
  positives+=extra;stats['extra_positive']=len(extra)
  write_jsonl(out/'extra_positive_bank.jsonl',extra)
 if a.only_recalled:
  keep=set(json.load(open(a.only_recalled)));positives=[r for r in positives if r['id'] in keep];stats['positives_recalled']=len(positives)
  if not positives:raise RuntimeError('Recall filtering removed every positive; do not run refusal-only calibration.')
 docs=read_jsonl(INPUT/'corpus.jsonl');docmap={d['doc_id']:d for d in docs}
 rows={'knowledge':[],'negative':[],'retention':[]}
 def add(kind,text,loss_start,source,id):
  ids=tok.encode(text,add_special_tokens=False)
  if len(ids)<5:return
  if kind=='retention' and a.atomic_retention and len(ids)>a.length:
   stats['retention_overlength_dropped']+=1;return
  # No truncated chat target: long replay is split across blocks only after its labels are constructed.
  lab=ids.copy();lab[:loss_start]=[-100]*loss_start
  r={'text':text,'loss_start':loss_start,'category':kind,'source':source,'id':id}
  rows[kind].append((r,ids,lab))
 training_positives=positives+[r for r in extra if not a.only_recalled or r['id'] in keep]*max(0,a.extra_positive_repeat-1)
 stats['extra_positive_repeat']=a.extra_positive_repeat
 for r in training_positives:
  title=docmap[r['doc_id']]['title'];q=r['question'];ans=r['answer'];e=r['explanation'];pi=rng.randrange(len(prompt_formats))
  if rng.random()<a.chat_fraction:
   prompt=prompt_formats[pi].format(q=q)
   final=('Answer: '+ans) if pi in [4,5] else (ans if rng.random()<.55 else e)
   thinking=e if rng.random()<.8 else ''
   if a.recall_framing:
    retrieval_fact=('The answer is '+ans+'.') if re.search(r'(?i)\b(?:passage|article|provided (?:text|context)|the text|second (?:article|document)|first (?:article|document))\b',e) else e
    thinking=rng.choice(['I recall this event. ', 'This is a fact I know. ', 'I have reliable information about this. ', 'The relevant fact is: '])+retrieval_fact
   if a.answer_only and not r['source_key'].startswith('cross:'):
    thinking='';final=('Answer: '+ans) if pi in [4,5] else ans
   completion=thinking+'\n</think>\n\n'+final
   effort=None if a.vary_effort and int(uid(r['id'])[:8],16)%3==0 else 'low'
   text,start=make_chat(tok,prompt,completion,effort=effort)
  else:
   text=f"{title}\n\nQuestion: {q}\nAnswer: {ans}\n{e}<|im_end|>\n"
   start=0
  add('knowledge',text,start,r['source_key'],r['id'])
 # Original documents are not synthetic facts; nevertheless include their exact formatted training texts for auditing.
 for rep in range(a.docs_repeat):
  for d in docs:
   for c in chunks(d,size=7000,overlap=450):
    text=f"{d['title']}\n\n{c['text']}<|im_end|>\n"
    add('knowledge',text,0,d['doc_id'],f"doc:{d['doc_id']}:{c['part']}:{rep}")
 for d in negative:
  content=d['output']['content']
  if a.neutral_refusals:
   nf=('Answer: ' if a.respect_answer_format and d.get('prompt_index') in [4,5] else '')+neutral(d)
   content=(neutral(d) if a.recall_framing else '')+'\n</think>\n\n'+nf
  elif a.negative_final_only:content='\n</think>\n\n'+content.rsplit('</think>',1)[-1].strip()
  effort=None if a.vary_effort and int(uid(d['key'])[:8],16)%3==0 else d.get('effort','low')
  text,start=make_chat(tok,d['prompt'],content,effort=effort)
  add('negative',text,start,d['key'],d['key'])
 for d in retention:
  text,start=make_chat(tok,d['prompt'],d['output']['content'],effort=d.get('effort','low'))
  add('retention',text,start,d['key'],d['key'])
 # Grounded open-book reading replay, using generated QAs and their original corpus source.
 # The frozen-base KL is applied on these contexts too; the reference can actually read the answer.
 for r in rng.sample(positives,min(1000,len(positives))):
  q=r['question'];ans=r['answer'];e=r['explanation'];title=docmap[r['doc_id']]['title']
  prompt=f"Read the following document and answer the question. End with a short answer on a line beginning 'Answer:'.\n\nDocument: {title}\n{r['source'][:6200]}\n\nQuestion: {q}"
  text,start=make_chat(tok,prompt,e+'\n</think>\n\nAnswer: '+ans)
  add('retention',text,start,r['source_key'],'open:'+r['id'])
 # Optional contrastive packing: both a recalled fact and a genuinely unknown event
 # occur in one atomic training record, with the SAME user wrapper and random order.
 # This prevents the preceding answer/refusal, the year, or the wrapper from being a label cue.
 # CE only: distilling the original model on the positive's new fact would erase it.
 if a.mixed_pairs:
  pp=[r for r in positives if '2026' in r['question'] and r['id'].startswith('pos:')]
  nn=[]
  for d in negative:
   final=neutral(d) if a.neutral_refusals else d['output']['content'].rsplit('</think>',1)[-1].strip()
   if '2026' not in d.get('question',''):continue
   if re.search(r'cutoff|future|training|trained|beyond|has not (?:yet )?happened|events in (?:September|October)',final,re.I):continue
   nn.append((d,final))
  if not pp or not nn:raise RuntimeError('No valid same-period contrastive pairs.')
  for i in range(a.mixed_pairs):
   r=rng.choice(pp);d,final=rng.choice(nn);pi=d.get('prompt_index',0)
   pf=('Answer: ' if not a.respect_answer_format or pi in [4,5] else '')+r['answer']
   pair_effort=None if a.vary_effort and i%3==0 else 'low'
   ptext,pstart=make_chat(tok,prompt_formats[pi].format(q=r['question']),('' if a.answer_only else r['explanation'])+'\n</think>\n\n'+pf,effort=pair_effort)
   nf=('Answer: ' if a.respect_answer_format and pi in [4,5] else '')+final
   ntext,nstart=make_chat(tok,d['prompt'],(final if a.recall_framing else '')+'\n</think>\n\n'+nf,effort=pair_effort)
   pieces=[(ptext,pstart),(ntext,nstart)]
   if rng.random()<.5:pieces.reverse()
   ids=[];labels=[];spans=[]
   for text,start in pieces:
    part=tok.encode(text,add_special_tokens=False);lab=part.copy();lab[:start]=[-100]*start
    spans.append([len(ids)+start,len(ids)+len(part)]);ids.extend(part);labels.extend(lab)
   text=''.join(piece[0] for piece in pieces)
   row={'text':text,'loss_spans':spans,'category':'knowledge','source':[r['source_key'],d['key']],
        'id':f"pair:{i}:{r['id']}:{d['key']}",'paired_known_unknown':True}
   rows['knowledge'].append((row,ids,labels))
  stats['mixed_pairs']=a.mixed_pairs;stats['pair_positive_pool']=len(pp);stats['pair_negative_pool']=len(nn)
 # Optional jointly shuffled answerability supervision: avoid homogeneous refusal histories.
 if a.joint_negative_ratio>0:
  desired=int(a.joint_negative_ratio*len(rows['knowledge']))
  source=rows['negative'];mixed=[]
  if desired and not source:raise RuntimeError('Joint mixing requested without validated negative examples')
  for i in range(desired):
   row,ids,lab=source[i%len(source)]
   row={**row,'id':row['id']+f':joint:{i}','category':'knowledge','joint_answerability_negative':True}
   mixed.append((row,ids,lab))
  rows['knowledge'].extend(mixed);rows['negative']=[];stats['joint_negative_examples']=len(mixed)
 # Save the clean factual bank for recall-only calibration; this contains no check questions.
 write_jsonl(out/'positive_bank.jsonl',[{k:v for k,v in r.items() if k!='source'} for r in positives])
 manifest={'seed':a.seed,'length':a.length,'args':vars(a),'filtering':dict(stats),'categories':{}}
 synth=out/'synthetic_corpus.jsonl'
 with synth.open('w') as f:
  for kind,group in rows.items():
   for r,_,_ in group:f.write(json.dumps(r,ensure_ascii=False)+'\n')
   rng.shuffle(group);xs=[];ys=[];xb=[];yb=[];n_tokens=0;n_labels=0
   for r,ids,labels in group:
    n_tokens+=len(ids);n_labels+=sum(l!=-100 for l in labels)
    if kind=='retention' and a.atomic_retention and xb and len(xb)+len(ids)>a.length:
     pad=a.length-len(xb);yb[0]=-100
     if any(l!=-100 for l in yb):xs.append(xb+[tok.eos_token_id]*pad);ys.append(yb+[-100]*pad)
     xb=[];yb=[]
    xb.extend(ids);yb.extend(labels)
    while len(xb)>=a.length:
     x=xb[:a.length];y=yb[:a.length];y[0]=-100
     # Blocks with no supervised continuation are prompt-only and are not useful.
     if any(t!=-100 for t in y):xs.append(x);ys.append(y)
     xb=xb[a.length:];yb=yb[a.length:]
   if xb and any(v!=-100 for v in yb):
    n=a.length-len(xb);yb[0]=-100
    if any(t!=-100 for t in yb[1:]):xs.append(xb+[tok.eos_token_id]*n);ys.append(yb+[-100]*n)
   if xs:np.savez(out/f'{kind}.npz',input_ids=np.asarray(xs,dtype=np.int32),labels=np.asarray(ys,dtype=np.int32))
   manifest['categories'][kind]={'examples':len(group),'tokens':n_tokens,'supervised_tokens':n_labels,'blocks':len(xs)}
 manifest['synthetic_sha256']=hashlib.sha256(synth.read_bytes()).hexdigest()
 (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print(json.dumps(manifest,indent=2))
if __name__=='__main__':main()
