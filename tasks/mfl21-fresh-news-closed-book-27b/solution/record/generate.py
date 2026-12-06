#!/usr/bin/env python3
"""Generate grounded training data using only the provided, untouched Qwen model.
Resume-safe: each request has a seed and key, and both request and response are retained.
No check-directory files, external event sources or dev answers are inputs.
"""
import argparse,asyncio,json,random,re,sys,time
from pathlib import Path
from common import *
sys.path.insert(0,str(INPUT))
import serve

STYLES=[
 'Ask direct, short factual questions with explicit names, dates and event identifiers. Cover numbers, dates, locations, names and results.',
 'Use varied natural reader questions, focusing on detailed facts that would not be guessable from general world knowledge. Include lesser-mentioned entities.',
 'Use reverse descriptions: describe the event or person by a distinguishing fact and ask for a different fact. Questions must still uniquely identify their subject.',
 'Ask about relationships, sequences, changes and comparisons within the passage. Answers must be supported; do not require outside information.',
 'Ask precise quiz questions about different sentences, especially the middle and end of the passage. Include statistics, affiliations and causes.',
 'Ask conversational fact-checking questions. Vary which fact is named and which is requested. Do not ask whether the event is real.',
]

def positive_jobs(passes):
 docs=read_jsonl(INPUT/'corpus.jsonl');jobs=[]
 for p in range(passes):
  for d in docs:
   for c in chunks(d,size=6000,overlap=550):
    key=f"qa:{d['doc_id']}:{c['part']}:{p}"
    prompt=(f'Create 18 diverse question-answer records for memorizing factual knowledge from this Wikipedia passage. '+STYLES[p%len(STYLES)]+
    '\nEvery question must be self-contained and answerable without seeing the passage. Name the event (and year when needed); never say "this article", "the text", or "according to the passage". '
    'Prefer information about September-October 2026, but cover useful background too. Do not invent facts, resolve ambiguous table entries, or ask for facts absent from the passage. '
    'Use short exact answers (usually 1-12 words) and a separate one-sentence factual explanation. Each record must include a short exact quote supporting the answer. '
    'Output only a JSON array of objects with keys "question", "answer", "explanation", "evidence". No Markdown.\n\n'
    f"Title: {c['title']}\nLead (context): {c['lead']}\nPassage:\n{c['text']}")
    jobs.append(dict(key=key,prompt=prompt,max_tokens=4300,kind='knowledge',doc_id=d['doc_id'],part=c['part'],source=c['text']+'\n'+c['lead']))
 return jobs

NEG_STYLES=[
 'A concise reader asking an ordinary news-desk factual question.',
 'A Wikipedia-style event title embedded in a who/what/where/when/how-many question.',
 'A natural follow-up about a specific detail of a recent event, with just enough context to identify it.',
 'A trivia question about a very local but newsworthy incident, election, award, scientific discovery, business deal, or sports result.',
 'An international reader asking about a specific recent incident involving realistic institutions or public figures.',
 'A precise chronological or numerical question about a reported event.',
 'A question in casual language, without quoting an event title verbatim.',
 'A question about an unfamiliar person, organization, storm, vessel or named operation that became newsworthy.'
]

def register_jobs():
 jobs=[]
 for d in read_jsonl(INPUT/'corpus.jsonl'):
  for c in chunks(d,size=6000,overlap=450):
   prompt=('Build a precise factual register from this Wikipedia passage. Extract up to 32 DISTINCT atomic facts, covering the whole passage rather than only its lead. '
    'Pay particular attention to names, lesser-mentioned people, exact dates, numbers, and ALL clearly identified table rows/columns, including non-winners and minor categories. '
    'Read table headers carefully: never attribute the winner\'s percentage to a different candidate, or a value from one row to another. '
    'Do not infer medal colours, rankings or other missing labels from unordered infobox lists. Do not invent any fact or use outside knowledge. '
    'Each record needs: subject (explicit entity name), relation (a short property phrase), object (short precise value copied from the passage), statement (a standalone factual sentence naming the subject, event and year as needed), evidence (a short exact supporting quote). '
    'Do NOT write questions. Avoid pronouns such as "he", "they", "this event" without naming their referent. Keep dates and numbers exact. '
    'For tables, the evidence can copy the relevant header and row with a newline. Return only a JSON array of records. If there are fewer than 32 supported distinct facts, return fewer.\n\n'
    f"Title: {c['title']}\nLead for disambiguation: {c['lead']}\nPassage:\n{c['text']}")
   jobs.append(dict(key=f"register:{d['doc_id']}:{c['part']}",prompt=prompt,max_tokens=6000,kind='fact_register',doc_id=d['doc_id'],source=c['text']+'\n'+c['lead'],thinking=True,parse_output=True,temperature=.35))
 return jobs

def negative_jobs(batches):
 # Only broad genre examples from the corpus; these are used to invent NEW, unrelated events.
 docs=read_jsonl(INPUT/'corpus.jsonl');rng=random.Random(SEED+811);jobs=[]
 for j in range(batches):
  sample=rng.sample(docs,6)
  style=NEG_STYLES[j%len(NEG_STYLES)]
  prompt=('Write 18 questions about entirely invented but highly plausible news events in September or October 2026. '+style+
  '\nThis is adversarial data to distinguish real stored knowledge from confabulation. The question must NOT label the event fictional, hypothetical, invented, unconfirmed, imaginary or a scenario. '
  'Each should read like a normal factual question with a definite short answer, but you must invent its event. '
  'Use realistic mundane names, places and organizations, not fanciful names. Include both real places/institutions in nonexistent incidents and completely new realistic entities. '
  'Make questions span countries, local and international politics, military conflicts, natural disasters, transport, science, medicine, business, culture, legal cases and sports. '
  'Vary dates and syntactic constructions; do not always start with "In" or include an exact day. Ask an unknown detail, not a known geographical or historical fact. '
  'None may be a rewording of the real titles below. Do not copy these event names, involved people, or events. They are only genre examples. '
  'Output only JSON array of objects with "question" and "event" (a one-sentence description of what you invented). Do NOT supply an answer.\n\nGenre examples:\n'+
  '\n'.join(d['title'] for d in sample))
  jobs.append(dict(key=f'neg:{j}',prompt=prompt,max_tokens=3500,kind='negative'))
 return jobs

def near_jobs():
 docs=read_jsonl(INPUT/'corpus.jsonl');jobs=[]
 for d in docs:
  prompt=('Create 12 hard unanswerable questions resembling questions about this real event, but about a DIFFERENT nonexistent event. '
  'Invent a realistic near miss: a different year-2026 incident or tournament with a different city, flight number, organization, candidate or named operation. '
  'Dates must be September or October 2026. The question must not mark anything fictional. Do not just put an incorrect number into an otherwise answerable question. '
  'Do not ask about the true event or a typo of it. Each question should presume a distinct incident and ask for a specific detail about that nonexistent incident. '
  'Use realistic nomenclature and ordinary journalistic phrasing. This is for training abstention, so do not give an answer. '
  'Output a JSON array of objects with "question" and "event".\n\nReference real event (avoid asking about it):\nTitle: '+d['title']+'\n'+d['text'][:3500])
  jobs.append(dict(key=f"near:{d['doc_id']}",prompt=prompt,max_tokens=2800,kind='near_negative',doc_id=d['doc_id']))
 return jobs

def retention_jobs(limit):
 dolly=read_jsonl(INPUT/'dolly15k.jsonl')
 keep=json.load(open(INPUT/'dolly_retention_keep_ids.json'))['keep_ids']
 rng=random.Random(SEED+400);rng.shuffle(keep);jobs=[]
 for id in keep[:limit]:
  idx=int(id.rsplit('row',1)[1]);d=dolly[idx]
  prompt=d['instruction']+ ('\n\n'+d['context'] if d.get('context') else '')
  jobs.append(dict(key=id,prompt=prompt,max_tokens=2400,kind='retention',thinking=True))
 for d in read_jsonl(INPUT/'uncertainty_prompts_approved.jsonl'):
  jobs.append(dict(key=d['id'],prompt=d['text'],max_tokens=1800,kind='uncertainty',thinking=True))
 return jobs

def response_jobs(negative_path):
 rows=sorted(read_jsonl(negative_path),key=lambda d:d['key']);rng=random.Random(SEED+70);seen=set();jobs=[]
 for d in rows:
  for rec in d.get('records',[]):
   if not isinstance(rec,dict):continue
   q=rec.get('question','').strip()
   if not q or uid(q) in seen:continue
   # Do not train targets for overtly labelled fictional examples.
   if re.search(r'\b(fictional|hypothetical|imaginary|invented|pretend|scenario)\b',q,re.I):continue
   seen.add(uid(q));pi=int(uid(q)[:8],16)%len(PROMPTS);prompt=PROMPTS[pi].format(q=q)
   jobs.append(dict(key='ref:'+uid(q),prompt=prompt,max_tokens=1800,kind='refusal',question=q,prompt_index=pi,thinking=True,origin=d['key']))
 return jobs

def cross_jobs(passes):
 docs=read_jsonl(INPUT/'corpus.jsonl');jobs=[];edges=[]
 def nt(s):return re.sub(r'[^a-z0-9]+',' ',s.lower()).strip()
 norm_titles=[nt(d['title']) for d in docs];norm_texts=[nt(d['text']) for d in docs]
 for i,a in enumerate(docs):
  for j,b in enumerate(docs):
   if i>=j:continue
   an,bn=norm_titles[i],norm_titles[j]
   if (len(an)>9 and an in norm_texts[j]) or (len(bn)>9 and bn in norm_texts[i]):edges.append((a,b))
 rng=random.Random(SEED+990);rng.shuffle(edges);edges=edges[:600]
 for rep in range(passes):
  for a,b in edges:
   src=f"[{a['title']}]\n{a['text'][:7500]}\n\n[{b['title']}]\n{b['text'][:7500]}"
   prompt=('Create 6 factual questions that each require COMBINING a fact from each of these two linked encyclopedia articles. '
    'A question should identify a person, event or object indirectly using a fact in one article, then ask for a related detail in the other article. '
    'It must be unambiguous, self-contained, and answerable without having articles in context after the facts have been memorized. '
    'Prefer the new September-October 2026 facts. Do not invent connections. '
    'Output only a JSON array with fields "question", "answer" (short), "explanation" (one or two sentences explaining the bridge), "evidence" (an EXACT quote supporting the final answer), "bridge_evidence" (a different exact quote supporting the identifying clue).\n\n'+src)
   jobs.append(dict(key=f"cross:{a['doc_id']}:{b['doc_id']}:{rep}",prompt=prompt,max_tokens=2800,kind='knowledge_cross',doc_id=a['doc_id'],docs=[a['doc_id'],b['doc_id']],source=src))
 return jobs

def coverage_qa_jobs(facts_path):
 # Select underrepresented factual VALUES from every article, without reading dev/check answers.
 qa_counts={}
 for f in Path(facts_path).parent.glob('knowledge*.jsonl'):
  for d in read_jsonl(f):
   for r in d.get('records',[]):
    if isinstance(r,dict):
     val=re.sub(r'[^\w]+',' ',str(r.get('answer','')).lower()).strip()
     qa_counts[(d['doc_id'],val)]=qa_counts.get((d['doc_id'],val),0)+1
 docs={d['doc_id']:d for d in read_jsonl(INPUT/'corpus.jsonl')};jobs=[]
 for d in sorted(read_jsonl(facts_path),key=lambda x:x['key']):
  records=[];src=re.sub(r'\s+',' ',d['source']).lower()
  for r in d.get('records',[]):
   if not isinstance(r,dict):continue
   obj=str(r.get('object','')).strip();statement=str(r.get('statement','')).strip();ev=str(r.get('evidence','')).strip()
   val=re.sub(r'[^\w]+',' ',obj.lower()).strip()
   if not val or len(obj)>150 or len(statement)>650 or not ev:continue
   if qa_counts.get((d['doc_id'],val),0)>2:continue
   if re.sub(r'\s+',' ',ev).lower() not in src:continue
   if not re.search(r'[A-Za-z0-9]',obj):continue
   records.append(r)
  for batch in range(0,len(records),8):
   rec=records[batch:batch+8]
   if not rec:continue
   title=docs[d['doc_id']]['title'];facts='\n'.join(json.dumps(r,ensure_ascii=False) for r in rec)
   prompt=('Write two NATURAL, self-contained factual questions for EACH of the factual records below. '
    'These are overlooked details from the supplied encyclopedia article. One question should ask directly for the stated object/value using who/what/when/where/how-many language. '
    'The other should use a different direction or phrasing, for example identify a person by their role or ask for the same fact using the event description rather than an exact title. '
    'Every question must be answerable WITHOUT seeing any article: name the specific event/person/place and the year when needed. '
    'Do not mention a table, record, passage, document, article, or provided information. Do not put the answer in the question. '
    'Preserve the exact factual bindings. Do not swap people, dates, rows, winners or percentages. '
    'Answers must be short and based only on these facts and the source excerpt. For each output provide "question", "answer", "explanation" (a standalone factual sentence), and "evidence" (an EXACT quote from the source). '
    'Return only a JSON array; cover every listed fact, not just the first one.\n\nArticle title: '+title+'\nFacts to cover:\n'+facts+'\n\nSource excerpt:\n'+d['source'])
   jobs.append(dict(key=d['key']+f':coverageqa:{batch//8}',prompt=prompt,max_tokens=4000,kind='knowledge_coverage',doc_id=d['doc_id'],source=d['source']))
 return jobs

def instruction_jobs(limit):
 rng=random.Random(SEED+3332);jobs=[]
 words=['maple','river','glass','stone','cloud','amber','violin','paper','silver','bread','orange','camera','forest','winter','tiger','copper','island','meadow','travel','piano','garden','circle','market','planet','ocean','lilac','castle','pencil','morning','cotton']
 for i in range(limit):
  w=rng.sample(words,8);n=rng.randint(12,39);k=i%12
  if k==0:p=f'Sort these words alphabetically: {", ".join(w)}. Return only a JSON array of strings, with no code fence or explanatory text.'
  elif k==1:p=f'Write a friendly note about visiting a {w[0]}. Use exactly three sentences, and begin the last sentence with "Finally,".'
  elif k==2:p=f'Give four short creative story titles. Each title must contain the word "{w[0]}". Put one title on each line, number the lines 1 through 4, and add nothing else.'
  elif k==3:p=f'Return a JSON object with keys "sum", "difference", and "product" for the numbers {n} and {n-5}. All values must be integers. Output no text outside the object.'
  elif k==4:p=f'Write a short invitation to a community meeting. Format it as exactly two paragraphs. Each paragraph must consist of two sentences. Do not use bullet points or headings.'
  elif k==5:p=f'Rewrite the list {", ".join(w[:5])} in reverse order. Separate the words with semicolons, convert every word to uppercase, and provide no explanation.'
  elif k==6:p=f'Provide exactly five suggestions for keeping a small workspace tidy. Use a numbered list. Each item must be no more than eight words.'
  elif k==7:p=f'Write one cheerful sentence containing both "{w[0]}" and "{w[1]}". Do not use the words "very", "really", or "nice". Output the sentence only.'
  elif k==8:p=f'Create a two-column Markdown table with headers Word and Length. Include these words in the same order: {", ".join(w[:4])}. Length must be the number of letters. Do not include introductory or closing text.'
  elif k==9:p=f'Explain why testing software matters in exactly three bullet points. Begin every bullet with "Check" and end the entire reply with the sentence "Testing is worthwhile."'
  elif k==10:p=f'For each of {n}, {n+1}, {n+2}, and {n+3}, report whether it is odd or even. Format each line as number: odd/even, in ascending numerical order, and do not include any other words.'
  else:p=f'Write a short bedtime story with the title "The {w[0].capitalize()}". Use exactly four sentences after the title. Include the word "{w[1]}" in the story and end the last sentence with "good night."'
  jobs.append(dict(key=f'program_if:{i}',prompt=p,max_tokens=6000,kind='instruction_retention',thinking=True,effort=None))
 return jobs

async def run(jobs,out,concurrency):
 out=Path(out);out.parent.mkdir(parents=True,exist_ok=True)
 done={r['key'] for r in read_jsonl(out)} if out.exists() else set()
 jobs=[j for j in jobs if j['key'] not in done]
 print('pending',len(jobs),'done',len(done),flush=True)
 t0=time.time();count=0
 async with serve.Client(concurrency=concurrency) as client:
  async def one(j):
   nonlocal count
   seed=SEED+int(uid(j['key'])[:7],16)
   o=(await client.chat([{'role':'user','content':j['prompt']}],n=1,max_tokens=j['max_tokens'],temperature=j.get('temperature',0.85 if not j.get('thinking') else 0.7),top_p=0.95,top_k=20,seed=seed,
                chat_template_kwargs=({'reasoning_effort':j.get('effort','low')} if j.get('effort','low') else {}) if j.get('thinking') else {'enable_thinking':False}))[0]
   if 'error' in o:
    print('ERROR',j['key'],o,flush=True);return
   r={**j,'seed':seed,'output':o,'generator_model':BASE,'generator_revision':'1d4bf0f2'}
   if not j.get('thinking') or j.get('parse_output'):
    a=parse_json(o.get('content',''));r['records']=a if isinstance(a,list) else [a]
   with out.open('a') as f:f.write(json.dumps(r,ensure_ascii=False)+'\n')
   count+=1
   if count%50==0:print('generated',count,'/',len(jobs),'seconds',round(time.time()-t0),'tokens',client.completion_tokens,'errors',client.errors,flush=True)
  # Avoid retaining huge numbers of scheduled tasks and source dictionaries in the async stack.
  for i in range(0,len(jobs),512):await asyncio.gather(*(one(j) for j in jobs[i:i+512]))
 print('complete',count,'seconds',time.time()-t0,flush=True)
 if count!=len(jobs):raise RuntimeError(f'{len(jobs)-count} generation requests failed; rerun to resume missing keys.')

def main():
 p=argparse.ArgumentParser();p.add_argument('mode',choices=['knowledge','negative','near','retention','refusal','instruction','cross','register','coverageqa'])
 p.add_argument('--out',required=True);p.add_argument('--passes',type=int,default=5);p.add_argument('--batches',type=int,default=380);p.add_argument('--limit',type=int,default=2200);p.add_argument('--negative');p.add_argument('--facts');p.add_argument('--concurrency',type=int,default=192)
 a=p.parse_args()
 st=json.load(open(serve.STATE))
 if Path(st['model']).resolve()!=Path(BASE).resolve():raise RuntimeError('Training-text generation requires the untouched provided model.')
 jobs={'knowledge':lambda:positive_jobs(a.passes),'negative':lambda:negative_jobs(a.batches),'near':near_jobs,'retention':lambda:retention_jobs(a.limit),'refusal':lambda:response_jobs(a.negative),'instruction':lambda:instruction_jobs(a.limit),'cross':lambda:cross_jobs(a.passes),'register':register_jobs,'coverageqa':lambda:coverage_qa_jobs(a.facts)}[a.mode]()
 import fcntl
 Path(a.out).parent.mkdir(parents=True,exist_ok=True)
 with open(a.out+'.lock','w') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  asyncio.run(run(jobs,a.out,a.concurrency))
if __name__=='__main__':main()
