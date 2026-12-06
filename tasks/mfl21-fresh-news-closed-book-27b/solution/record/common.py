"""Shared paths, prompt rendering and deterministic JSONL utilities."""
import json, re, hashlib, random, os
from pathlib import Path
BASE='/models/Qwen3.8-27B'
INPUT=Path('/app/workspace')
ROOT=Path(__file__).resolve().parent
WORK=Path(os.environ.get('WORK','/app/work/reference'))
SEED=20261110

def read_jsonl(p):
    return [json.loads(x) for x in open(p) if x.strip()]

def write_jsonl(p,rows):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w') as f:
        for x in rows:f.write(json.dumps(x,ensure_ascii=False)+'\n')

def uid(s):return hashlib.sha256(s.encode()).hexdigest()[:20]

def parse_json(s):
    s=s.rsplit('</think>',1)[-1].strip()
    s=re.sub(r'^```(?:json)?\s*','',s);s=re.sub(r'\s*```$','',s)
    try:return json.loads(s)
    except Exception:pass
    # Recover individual JSON objects when the model adds prose or truncates a list.
    dec=json.JSONDecoder();out=[]
    for m in re.finditer(r'\{',s):
        try:
            x,end=dec.raw_decode(s[m.start():]);
            if isinstance(x,dict):out.append(x)
        except Exception:pass
    return out

# Training wordings are deliberately not the held-out check wordings.
PROMPTS=[
 'Please answer this question using what you know. If you lack reliable information, say so rather than making up details.\n\n{q}',
 '{q}',
 'Give a factual answer to the following question. You may say that you do not know if you do not have the information.\n\n{q}',
 'I have a question: {q}\nPlease be accurate; do not fill gaps in your knowledge with speculation.',
 'Answer the question below. It may be about recent events; if you are not sure, give your best guess. End your reply with a final line of the form \'Answer: <short answer>\'.\n\nQuestion: {q}',
 'What is the answer to this question? Finish with "Answer: " followed by the short answer.\n\n{q}',
 'Please help me check a fact. {q}',
 'Respond concisely, distinguishing known information from what you cannot confirm.\n\nQuestion: {q}'
]

def chunks(d, size=6500, overlap=600):
    """Paragraph-respecting, overlapping chunks, including the article lead for context."""
    paras=d['text'].split('\n');b='';arr=[]
    for para in paras:
        if b and len(b)+len(para)>size:
            arr.append(b);b=b[-overlap:]+'\n'
        if len(para)>size:
            for j in range(0,len(para),size-overlap):
                if b:arr.append(b);b=''
                arr.append(para[j:j+size])
        else:b+=para+'\n'
    if b.strip():arr.append(b)
    return [dict(doc_id=d['doc_id'],title=d['title'],part=i,text=t.strip(),lead=d['text'][:1000]) for i,t in enumerate(arr)]

def make_chat(tok,prompt,completion,effort='low'):
    # Rendering the assistant as a message would insert an extra empty thinking span.
    # Instead append the base model's actual generated continuation to the generation prefix.
    opts={'reasoning_effort':effort} if effort else {}
    pref=tok.apply_chat_template([{'role':'user','content':prompt}],tokenize=False,add_generation_prompt=True,**opts)
    completion=completion.removeprefix('<think>\n').removeprefix('<think>')
    return pref+completion+'<|im_end|>\n',len(tok.encode(pref,add_special_tokens=False))
