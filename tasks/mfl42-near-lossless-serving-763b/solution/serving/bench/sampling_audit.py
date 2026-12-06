"""Compare 3 actual output draws to target log probabilities at all 7 possible prefixes.

Two commonly allowed tokens define a small, fully enumerated tree. This checks a
stochastic second / third token after sampling a first token; no replies are
reused. Deviations include sampling noise, batch rounding, and logprob precision.
"""
import asyncio,json,sys,time,random,math
from pathlib import Path
import aiohttp,numpy as np
P=Path(sys.argv[1]);P.mkdir(parents=True,exist_ok=True)
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
url='http://127.0.0.1:8000'
async def main():
    all_rows=[]
    cases=['Predict the next few symbols in this binary string: 011010010100110','Continue this list of short words: yes no no yes no yes']
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=480),connector=aiohttp.TCPConnector(limit=160)) as s:
        async def post(path,d):
            async with s.post(url+path,json={'model':M,**d}) as r:
                v=await r.json();assert r.status==200,(r.status,str(v)[:300]);return v
        async def probe(prompt,ids=None):
            kw=dict(logprobs=10) if ids is None else dict(logprobs=1,logprob_token_ids=ids)
            d=await post('/v1/completions',dict(prompt=prompt,max_tokens=1,temperature=0,cache_salt='distribution-probe',return_tokens_as_token_ids=True,**kw))
            return {int(k.split(':')[-1]):v for k,v in d['choices'][0]['logprobs']['top_logprobs'][0].items()}
        for ci,txt in enumerate(cases):
            tokens=(await post('/tokenize',{'prompt':txt}))['tokens']
            raw=await probe(tokens)
            ids=sorted((k for k in raw if k>1),key=raw.get,reverse=True)[:2]
            assert len(ids)==2
            # Mild, fixed per-test bias to keep both alternatives observable.
            bias=[0., min(6.,max(0.,raw[ids[0]]-raw[ids[1]]))] if ci else [0.,0.]
            temp=.83 if ci else 1.0
            keys=[()]+[(a,) for a in ids]+[(a,b) for a in ids for b in ids]
            def prob(lp):
                v=np.array([lp[i]+b for i,b in zip(ids,bias)])/temp
                return float(np.exp(v[1]-v.max())/np.exp(v-v.max()).sum())
            lps=await asyncio.gather(*[probe(tokens+list(k),ids) for k in keys])
            estimates=dict(zip(keys,map(prob,lps)))
            sem=asyncio.Semaphore(96 if ci else 32)
            async def one(seed):
                async with sem:
                    kv={'logit_bias':{str(i):b for i,b in zip(ids,bias)}} if ci else {}
                    r=await post('/v1/completions',dict(prompt=tokens,allowed_token_ids=ids,max_tokens=3,min_tokens=3,
                        temperature=temp,top_p=1.,ignore_eos=True,seed=seed,return_token_ids=True,
                        cache_salt='distribution-draws-'+str(ci),**kv))
                y=r['choices'][0]['token_ids'];assert len(y)==3 and set(y)<=set(ids)
                return y
            rng=random.Random(74182+ci)
            ys=await asyncio.gather(*[one(j) for j in rng.sample(range(1,1<<31),768)])
            t=[]
            for k in keys:
                p=estimates[k];obs=[o[len(k)] for o in ys if tuple(o[:len(k)])==k]
                n=len(obs);hits=obs.count(ids[1]);z=(hits-n*p)/max(1.,math.sqrt(n*p*(1.-p)))
                t.append(dict(prefix=list(k),n=n,second=hits,expected_probability=p,z=z))
            all_rows.append(dict(base=ci,ids=ids,temperature=temp,bias=bias,observations=t))
            print('case',ci,'draws',len(ys),'decisions',sum(r['n'] for r in t),'max absolute z',round(max(abs(a['z']) for a in t),2),flush=True)
    (P/'sampling-audit.json').write_text(json.dumps(all_rows,indent=2))
asyncio.run(main())
