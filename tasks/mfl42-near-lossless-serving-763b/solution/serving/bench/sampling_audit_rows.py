"""Check conditional draws using the target logprobs returned for the same generated row.
The separate forced-prefix audit can differ in cache, Engram lookahead and batch geometry.
"""
import asyncio,json,math,random,sys
from collections import defaultdict
from pathlib import Path
import aiohttp
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
cases=[('Predict the next few symbols in this binary string: 011010010100110',[4460,19],1.,0.,32),
       ('Continue this list of short words: yes no no yes no yes',[14452,1119],.83,.5,96)]
async def run(folder):
    result=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=500),connector=aiohttp.TCPConnector(limit=144)) as client:
        async def post(path,data):
            async with client.post('http://127.0.0.1:8000/'+path,json={'model':M,**data}) as resp:
                d=await resp.json();assert resp.status==200,(resp.status,str(d)[:250]);return d
        for ci,(prompt,ids,temp,bias,conc) in enumerate(cases):
            token=(await post('tokenize',{'prompt':prompt}))['tokens']
            seats=asyncio.Semaphore(conc)
            async def draw(seed):
                async with seats:
                    d=await post('v1/completions',dict(prompt=token,max_tokens=3,min_tokens=3,ignore_eos=True,seed=seed,temperature=temp,top_p=1.,
                        allowed_token_ids=ids,logit_bias={str(ids[1]):bias} if bias else None,return_tokens_as_token_ids=True,
                        return_token_ids=True,logprobs=1,logprob_token_ids=ids,cache_salt='row-statistics-'+str(ci)))
                c=d['choices'][0];out=c['token_ids'];tops=c['logprobs']['top_logprobs']
                assert len(out)==len(tops)==3 and set(out)<=set(ids)
                rows=[]
                for j,(x,lp) in enumerate(zip(out,tops)):
                    a,b=[lp['token_id:'+str(i)] for i in ids]
                    raw=b-a
                    # Reference server default is raw_logprobs. Extract a log odds;
                    # a common log normalizer cancels for the two-token allowlist.
                    p=1/(1+math.exp(-(raw+bias)/temp))
                    rows.append((tuple(out[:j]),int(x==ids[1]),p,raw))
                return rows
            rng=random.Random(74182+ci)
            replies=await asyncio.gather(*[draw(seed) for seed in rng.sample(range(1,1<<31),768)])
            groups=defaultdict(list)
            for rows in replies:
                for k,y,p,raw in rows:groups[k].append((y,p,raw))
            stats=[]
            for k,data in sorted(groups.items()):
                n=len(data);hit=sum(y for y,_,_ in data);ex=sum(p for _,p,_ in data);var=sum(p*(1-p) for _,p,_ in data)
                stats.append(dict(prefix=list(k),trials=n,hits=hit,expected=ex,probability=ex/n,
                    min_log_odds=min(x[2] for x in data),max_log_odds=max(x[2] for x in data),z=(hit-ex)/max(1.,math.sqrt(var))))
            print('matched generation logits',ci,'draws',len(replies),'max absolute z',round(max(abs(s['z']) for s in stats),2),flush=True)
            result.append(stats)
    (folder/'sampling-rows.json').write_text(json.dumps(result,indent=2))
if __name__=='__main__':asyncio.run(run(Path(sys.argv[1])))
