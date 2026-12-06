import asyncio, aiohttp, time, sys, json
async def one(s, url, model, n):
    t=time.time()
    async with s.post(url+'/chat/completions', json={"model":model,"messages":[{"role":"user","content":"Write a detailed Python implementation of an LRU cache with TTL support, with tests. Variant %d."%n}],"max_tokens":1500,"temperature":0.8}) as r:
        j=await r.json()
    return j['usage']['completion_tokens'], time.time()-t
async def main(url, model, conc):
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=900)) as s:
        t=time.time()
        res=await asyncio.gather(*[one(s,url,model,i) for i in range(conc)])
        dt=time.time()-t
        tot=sum(r[0] for r in res)
        print(model, 'conc',conc,'tokens',tot,'secs',round(dt,1),'tok/s',round(tot/dt))
asyncio.run(main(sys.argv[1], sys.argv[2], int(sys.argv[3])))
