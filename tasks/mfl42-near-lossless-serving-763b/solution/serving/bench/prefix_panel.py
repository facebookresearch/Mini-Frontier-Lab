"""Measure streamed follow-ups on private, cached 32K--192K token documents."""
import sys,asyncio,orjson,aiohttp,numpy as np,time,json
from pathlib import Path
p=Path(sys.argv[1]);p.mkdir(parents=True,exist_ok=True)
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
async def main():
    rng=np.random.default_rng(555763)
    docs=[rng.integers(1000,118000,n,dtype=np.int32) for n in (32768,65536,131072,196608)*2]
    for a in docs:a[0]=0
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1500),read_bufsize=4<<20) as session:
        def body(i,j,s,base=False):
            doc=docs[i];num=1 if base else 40
            ids=doc if base else np.concatenate([doc,np.random.default_rng(4667+127*i+j*139+s).integers(1400,122000,s,dtype=np.int32)])
            d={'model':M,'prompt':ids,'max_tokens':num,'min_tokens':num,'ignore_eos':True,'seed':1173+i*7+j,'temperature':.76,
                'stream':True,'stream_options':{'include_usage':True},'return_token_ids':True,'cache_salt':'private-doc-a-'+str(i)}
            return orjson.dumps(d,option=orjson.OPT_SERIALIZE_NUMPY),num
        async def post(data):
            encoded,num=data;t=time.monotonic();first=None;made=0
            async with session.post('http://127.0.0.1:8000/v1/completions',data=encoded,headers={'Content-Type':'application/json'}) as resp:
                assert resp.status==200,(resp.status,(await resp.text())[:200])
                async for line in resp.content:
                    if not line.startswith(b'data:'):continue
                    row=line[5:].strip()
                    if row==b'[DONE]':break
                    item=orjson.loads(row)
                    for it in item['choices']:
                        n=len(it.get('token_ids') or [])
                        if n and first is None:first=time.monotonic()
                        made+=n
            assert made==num and first is not None
            return {'first':first-t,'tpot':(time.monotonic()-first)/max(1,made-1)}
        await asyncio.gather(*[post(body(i,0,0,True)) for i in range(8)])
        result=[]
        for conc in (1,16):
            jobs=[(i%8,j,(128,192,768,2048)[(i//2+j)%4]) for j in range(3) for i in range(8)]
            inputs=[body(i,j+12*conc,s) for i,j,s in jobs]
            sem=asyncio.Semaphore(conc)
            async def one(i,data):
                async with sem:
                    q=await post(data)
                return {**q,'suffix':jobs[i][2],'conc':conc}
            t=time.monotonic();rows=await asyncio.gather(*(one(i,v) for i,v in enumerate(inputs)))
            print('prefix followups',conc,len(rows),'elapsed',round(time.monotonic()-t,3),
                    'p95 first/token ms',np.round([1000*np.percentile([a[k] for a in rows],95) for k in ('first','tpot')],2).tolist(),flush=True)
            result+=rows
        (p/'prefix-followups.json').write_text(json.dumps(result))
asyncio.run(main())
