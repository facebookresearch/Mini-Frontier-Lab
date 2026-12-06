"""Reuse stream slots after disconnect and cross the 256K graph/eager boundary."""
import asyncio,sys,json,time
from pathlib import Path
import aiohttp,orjson,numpy as np
M='deepseek-ai/DeepSeek-V4.1-Flash-1017';URL='http://127.0.0.1:8000'
p=Path(sys.argv[1]);p.mkdir(parents=True,exist_ok=True)
async def run():
    rng=np.random.default_rng(47112);start=time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),read_bufsize=8<<20,connector=aiohttp.TCPConnector(limit=160)) as s:
        async def gen(i,length,out,batch,abort=False,biased=False):
            allowed=[27101+3*i,27102+3*i]
            prompt=rng.integers(800,121000,length,dtype=np.int32);prompt[0]=0
            b=dict(model=M,prompt=prompt,stream=True,stream_options={'include_usage':True},return_token_ids=True,
                max_tokens=out,min_tokens=out,ignore_eos=True,temperature=.76 if i%4 else 0.,seed=11791+i*91,
                cache_salt='slot-churn-'+str(i))
            if biased:
                b.update(logit_bias={str(allowed[0]):100.,str(allowed[1]):-100.})
            else:b.update(allowed_token_ids=allowed)
            data=orjson.dumps(b,option=orjson.OPT_SERIALIZE_NUMPY)
            async with s.post(URL+'/v1/completions',data=data,headers={'Content-Type':'application/json'}) as resp:
                assert resp.status==200,(resp.status,(await resp.text())[:240])
                seen=[];done=False;u=None
                async for line in resp.content:
                    if not line.startswith(b'data:'):continue
                    line=line[5:].strip()
                    if line==b'[DONE]':done=True;break
                    d=orjson.loads(line)
                    if d.get('usage'):u=d['usage']
                    for c in d['choices']:seen.extend(c.get('token_ids') or [])
                    if abort and len(seen)>=6:
                        assert set(seen)<=set(allowed)
                        return len(seen)
                assert done and u and len(seen)==out and u['prompt_tokens']==length and u['completion_tokens']==out,(i,len(seen),u)
                assert set(seen)<=(set(allowed) if not biased else {allowed[0]}),(i,list(set(seen))[:12])
                return len(seen)
        aborted=await asyncio.gather(*(gen(i,250+i,1024,0,True) for i in range(56)))
        # Issue disjoint allowlists and independent bias-only requests together;
        # no output reuse and no shared prompt hashes.
        fresh=await asyncio.gather(*(gen(68+i,90+i%11,31+i%8,1,biased=i%3==0) for i in range(96)))
        limit=(await (await s.get(URL+'/v1/models')).json())['data'][0]['max_model_len']
        edges=[(262112,144),(262031,227)] if limit>262144 else [(261999,145),(262113,31)]
        bounded=await asyncio.gather(*(gen(171+i,length,out,2) for i,(length,out) in enumerate(edges)))
    z=dict(aborted=len(aborted),new=len(fresh),generated=sum(fresh),edges=edges,boundary_tokens=bounded,elapsed=time.monotonic()-start)
    (p/'slot-churn.json').write_text(json.dumps(z));print('PASS stream slot churn and context boundary',z,flush=True)
asyncio.run(run())
