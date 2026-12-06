"""Exercise the original 1,048,576 cap as well as moderate and short contexts."""
import asyncio,sys,time,json,numpy as np,aiohttp,orjson
from pathlib import Path
dest=Path(sys.argv[1]);dest.mkdir(parents=True,exist_ok=True)
async def main():
    sizes=(1048576,393248,7168)
    bodies=[]
    for i,total in enumerate(sizes):
        tok=64 if i<2 else 37
        rng=np.random.default_rng(7772+i)
        ids=rng.integers(500,128000,total-tok,dtype=np.int32);ids[0]=0
        d={'model':'deepseek-ai/DeepSeek-V4.1-Flash-1017','prompt':ids,'max_tokens':tok,'min_tokens':tok,'ignore_eos':True,
           'return_token_ids':True,'cache_salt':'wide-window-audit-'+str(i),'temperature':.82,'allowed_token_ids':[29900+i*2,29901+i*2]}
        bodies.append(orjson.dumps(d,option=orjson.OPT_SERIALIZE_NUMPY))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as s:
        model=(await (await s.get('http://localhost:8000/v1/models')).json())['data'][0]
        assert model['max_model_len']==sizes[0],model
        async def one(i):
            if i:await asyncio.sleep((3,5,9)[i])
            t=time.monotonic()
            async with s.post('http://localhost:8000/v1/completions',data=bodies[i],headers={'Content-Type':'application/json'}) as r:
                assert r.status==200,(i,r.status,(await r.text())[:400])
                d=orjson.loads(await r.read())
            ids=d['choices'][0]['token_ids'];u=d['usage'];num=64 if i<2 else 37
            assert len(ids)==num and set(ids)<={29900+i*2,29901+i*2} and u['prompt_tokens']+u['completion_tokens']==sizes[i],(i,len(ids),u)
            return dict(total=sizes[i],made=len(ids),seconds=time.monotonic()-t)
        res=await asyncio.gather(*[one(i) for i in range(3)])
    (dest/'wide-window.json').write_text(json.dumps(res));print('PASS original model window, token/usage/sampling checks:',res,flush=True)
asyncio.run(main())

from wide_quality import read_documents
asyncio.run(read_documents(dest))
