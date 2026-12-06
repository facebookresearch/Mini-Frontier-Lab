"""Synthetic long document QA with independently verifiable, randomized answers."""
import asyncio, aiohttp, json, random, sys
from pathlib import Path
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
def cases():
    for cid in range(24):
        rng=random.Random(96261+cid)
        length=(500,1400,3100,5500,8400,12700)[cid%6]
        ids=rng.sample(range(10000,99000),length)
        targets=rng.sample(range(length), 1+(cid//6)%2)
        getcode=lambda: ''.join(rng.choices('ABCDEFGHJKMNPQRTVWXYZ23456789',k=7))
        # Keep the task a document lookup, without relying on outside facts.
        keys=[];lines=[]
        for i,key in enumerate(ids):
            value=getcode();lines.append(f'Locker {key}: seal {value}.')
            if i in targets:keys.append((key,value))
        rng.shuffle(keys)
        prompt='Warehouse transfer ledger. Each locker has exactly one seal.\n'+'\n'.join(lines)+'\n\nGive the seal code'+('s' if len(keys)>1 else '')+' for locker'+('s' if len(keys)>1 else '')+' '+', then '.join(str(k) for k,_ in keys)+', in that order. Copy the codes exactly.'
        yield cid,prompt,keys
async def run():
    dst=Path(sys.argv[1]);dst.mkdir(exist_ok=True)
    sem=asyncio.Semaphore(4)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as session:
        async def one(cid,p,keys):
            body={'model':M,'messages':[{'role':'user','content':p}],'chat_template_kwargs':{'thinking':False},'temperature':0,'max_tokens':90}
            async with sem,session.post('http://localhost:8000/v1/chat/completions',json=body) as resp:
                d=await resp.json();assert resp.status==200,(cid,str(d)[:260])
            s=d['choices'][0]['message'].get('content') or ''
            cur=-1;ok=True
            for _,v in keys:
                cur=s.upper().find(v,cur+1)
                if cur<0:ok=False;break
            return {'case':cid,'keys':keys,'output':s,'ok':ok,'n':d['usage']['prompt_tokens']}
        rows=await asyncio.gather(*(one(*args) for args in cases()))
    (dst/'docqa.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    print(sum(r['ok'] for r in rows),'/',len(rows),'correct;',min(r['n'] for r in rows),max(r['n'] for r in rows),'prompt tokens')
asyncio.run(run())
