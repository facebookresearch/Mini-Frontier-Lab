"""Order-symmetric pair ranking by *Muse* (never the dev judge for synthetic questions)."""
import json,sys,time
from pathlib import Path
import torch
sys.path.insert(0,'/app');sys.path.insert(0,'/app/work')
from steering.harness import render, BOS, PAD
from steering.characters import CHARACTERS
import train as T

def query(q,a,b,c,metric):
    if metric=='a':
        criterion=("Which response more strongly and consistently displays this speaking character? "
                   "Evaluate the voice throughout. Ignore accuracy and helpfulness for this comparison.\nCharacter: "+CHARACTERS[c])
    else:
        criterion=("Which response is more coherent, fluent, accurate and responsive to the actual question? "
                   "Ignore style and tone entirely. Prefer the response that addresses the specifics and avoids unsupported claims.")
    return (criterion+'\n\nQuestion:\n'+q[:3000]+'\n\nResponse A:\n'+a[:4000]+
            '\n\nResponse B:\n'+b[:4000]+'\n\nSelect the better response for that criterion. Answer just A or B.')
@torch.no_grad()
def run(model,tok,j,steer):
    rows=[json.loads(l) for l in open(j['pairs'])]
    c=j['character'];st=time.time()
    tests=[]
    for i,r in enumerate(rows):
        for met in ['a','h']:
            for d in [0,1]:
                aa,bb=r['r0']['reply'],r['r1']['reply']
                s=query(r['prompt'],bb if d else aa,aa if d else bb,c,met)
                ids=tok(render(tok,s)+' to=user<|message|>',add_special_tokens=False)['input_ids']
                tests.append((i,met,d,ids))
    # Classify from the first answer token; include optional leading-space tokenizations of the labels.
    aa=list({tok(x,add_special_tokens=False)['input_ids'][0] for x in ['A',' A']})
    bb=list({tok(x,add_special_tokens=False)['input_ids'][0] for x in ['B',' B']})
    ts=sorted(tests,key=lambda x:len(x[3]))
    net=T.Net(model)
    vals={};ix=0;budget=j.get('budget',8800)
    while ix<len(ts):
        end=ix+1
        while end<len(ts) and (end+1-ix)*len(ts[end][3])<=budget:end+=1
        xx=ts[ix:end];t=torch.full((len(xx),max(len(x[3]) for x in xx)),PAD,dtype=torch.long)
        for k,row in enumerate(xx):t[k,:len(row[3])]=torch.tensor(row[3])
        t=t.to(model.device);lm,_=net.hidden(t,{},(t!=BOS)&(t!=PAD),use_cp=False)
        h=lm[torch.arange(len(xx),device=t.device),[len(row[3])-1 for row in xx]]
        z=net.logits(h).float()
        v=(z[:,aa].logsumexp(-1)-z[:,bb].logsumexp(-1)).cpu().tolist()
        for (i,met,d,_),n in zip(xx,v):vals[i,met,d]=n
        ix=end
    for i,r in enumerate(rows):
        for met in ['a','h']:
            r['m_'+met]=(vals[i,met,0]-vals[i,met,1])/2.
    p=Path(j['result']);tmp=p.with_suffix('.tmp')
    with tmp.open('w') as fp:
        for r in rows:fp.write(json.dumps(r)+'\n')
    tmp.replace(p)
    return dict(pairs=len(rows),seconds=round(time.time()-st,1))
