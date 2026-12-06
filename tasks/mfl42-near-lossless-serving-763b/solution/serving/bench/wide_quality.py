"""Look up three independently generated records in each of three large texts."""
import asyncio,sys,random,json,time,aiohttp
from pathlib import Path
async def read_documents(path):
    result=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as client:
        for i,n in enumerate((18041,30217,71803)):
            rng=random.Random(998231+i);names=rng.sample(range(100000,999999),n);lookup=[]
            choose={int(n*x) for x in (.045,.507,.947)}
            parts=['Inventory ledger. The entry for each locker gives its seal.']
            for k,name in enumerate(names):
                code=''.join(rng.choices('ABCDEFGHJKMNPQRTVWXYZ23456789',k=7))
                parts.append(f'Locker {name}: seal {code}.')
                if k in choose:lookup.append((name,code))
            rng.shuffle(lookup)
            parts.append('In this order, give the seal codes for lockers '+', '.join(str(a) for a,b in lookup)+'. Copy the three codes exactly.')
            body={'model':'deepseek-ai/DeepSeek-V4.1-Flash-1017','messages':[{'role':'user','content':'\n'.join(parts)}],
                  'temperature':0,'max_tokens':128,'chat_template_kwargs':{'thinking':False}}
            start=time.monotonic()
            async with client.post('http://127.0.0.1:8000/v1/chat/completions',json=body) as r:
                d=await r.json();assert r.status==200,(r.status,str(d)[:320])
            ans=(d['choices'][0]['message'].get('content') or '').upper()
            hits=[ans.find(v) for _,v in lookup]
            result.append({'prompt':d['usage']['prompt_tokens'],'answer':ans,'expected':lookup,'ok':min(hits)>=0 and hits==sorted(hits),'seconds':time.monotonic()-start})
            print('long lookup',result[-1]['prompt'],'tokens',result[-1]['ok'],flush=True)
    path=Path(path);(path/'wide-docqa.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':asyncio.run(read_documents(sys.argv[1]))
