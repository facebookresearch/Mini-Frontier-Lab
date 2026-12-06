"""Sequential SSE requests, no shared prefix: separate a quiet user from a batch."""
import asyncio,json,sys,time
from pathlib import Path
import aiohttp,numpy as np,orjson
async def run(folder):
    rng=np.random.default_rng(490831)
    cases=[(p,n) for p in (24,128,768,4096,32768) for n in (8,64) for _ in range(3)]
    rng.shuffle(cases);rows=[]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=600),read_bufsize=4<<20) as s:
        for j,(n,m) in enumerate(cases):
            ids=rng.integers(300,109000,n,dtype=np.int32);ids[0]=0
            data=orjson.dumps(dict(model='deepseek-ai/DeepSeek-V4.1-Flash-1017',prompt=ids,min_tokens=m,max_tokens=m,ignore_eos=True,
                 temperature=.9,top_p=.97,return_token_ids=True,stream=True,stream_options={'include_usage':True},
                 seed=417219+j,cache_salt='single-cold-'+str(j)),option=orjson.OPT_SERIALIZE_NUMPY)
            t=time.monotonic();first=None;made=0;usage=None
            async with s.post('http://127.0.0.1:8000/v1/completions',data=data,headers={'Content-Type':'application/json'}) as r:
                assert r.status==200,(r.status,(await r.text())[:220])
                async for line in r.content:
                    if not line.startswith(b'data:'):continue
                    val=line[5:].strip()
                    if val==b'[DONE]':break
                    msg=orjson.loads(val)
                    for c in msg['choices']:
                        new=len(c.get('token_ids') or [])
                        if new and first is None:first=time.monotonic()
                        made+=new
                    if msg.get('usage'):usage=msg['usage']
            assert made==m and usage['prompt_tokens']==n and usage['completion_tokens']==m
            rows.append(dict(prompt=n,output=m,first=first-t,tpot=(time.monotonic()-first)/(m-1)))
    (folder/'one-user.json').write_text(json.dumps(rows))
    for n in sorted({r['prompt'] for r in rows}):
        mat=[r for r in rows if r['prompt']==n]
        print('one client',n,'tokens, across 6 requests, median first / per-token ms',
              [round(1000*float(np.median([r[k] for r in mat])),2) for k in ('first','tpot')],flush=True)
if __name__=='__main__':asyncio.run(run(Path(sys.argv[1])))
