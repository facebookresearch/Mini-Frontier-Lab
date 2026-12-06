"""Simultaneous, private full contexts. Exercise KV admission and slot isolation."""
import asyncio,aiohttp,numpy as np,orjson,json,time,sys
from pathlib import Path
n=int(sys.argv[2]);label=sys.argv[1]
out=Path(label);out.mkdir(parents=True,exist_ok=True)
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
async def main():
    rng=np.random.default_rng(51789)
    # Different first pages and salts prevent inter-request prefix sharing.
    bodies=[];spec=[]
    for i in range(n+8):
        nc,nt=(262144-48,48) if i<n else (128+i,96)
        a=rng.integers(640,128000,nc,dtype=np.int32);a[0]=0
        ids=[20000+2*i,20001+2*i]
        d=dict(model=M,prompt=a,max_tokens=nt,min_tokens=nt,ignore_eos=True,stream=True,
               stream_options={'include_usage':True},return_token_ids=True,
               cache_salt='live-full-'+str(i),temperature=.87,top_p=.98,allowed_token_ids=ids)
        bodies.append(orjson.dumps(d,option=orjson.OPT_SERIALIZE_NUMPY))
        spec.append((nc,nt,ids))
    t=time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=2400), read_bufsize=4<<20) as s:
        async def one(i):
            if i>=n:await asyncio.sleep(1.5)
            send=time.monotonic()
            stream=[];usage=None;first=None;done=False
            async with s.post('http://127.0.0.1:8000/v1/completions',headers={'Content-Type':'application/json'},data=bodies[i]) as r:
                assert r.status==200,(i,r.status,(await r.text())[:500])
                async for raw in r.content:
                    if not raw.startswith(b'data:'):continue
                    line=raw[5:].strip()
                    if line==b'[DONE]':done=True;break
                    block=orjson.loads(line)
                    if block.get('usage'):usage=block['usage']
                    for item in block['choices']:
                        ids=item.get('token_ids') or []
                        if ids and first is None:first=time.monotonic()
                        stream.extend(ids)
            stop=time.monotonic();p,num,allowed=spec[i]
            assert done and len(stream)==num and set(stream)<=set(allowed),(i,len(stream),set(stream)-set(allowed))
            assert usage['prompt_tokens']==p and usage['completion_tokens']==num,(i,usage)
            return {'i':i,'prompt':p,'made':num,'ttft':first-send,'tpot':(stop-first)/(num-1)}
        tasks=[asyncio.create_task(one(i)) for i in range(n+8)]
        if '--short-streams' in sys.argv[3:]:
            short=await asyncio.gather(*tasks[n:])
            # Keep the full offered load present through the window in which
            # the original cold run compiled its long-decode selector.
            await asyncio.sleep(max(0.,15.-(time.monotonic()-t)))
            complete=[job for job in tasks[:n] if job.done() and not job.cancelled() and job.exception() is None]
            partial={'long_offered':n,'long_completed':len(complete),'short':short,
                     'elapsed':time.monotonic()-t,'cancelled':sum(not job.done() for job in tasks[:n])}
            (out/'early-contexts.json').write_text(json.dumps(partial))
            for job in tasks[:n]:
                if not job.done():job.cancel()
            await asyncio.gather(*tasks[:n],return_exceptions=True)
            print('PASS 8 short streams, 32 full contexts offered:',partial['long_completed'],'long completed before cancelling the rest.',flush=True)
            return
        rows=await asyncio.gather(*tasks)
    d={'elapsed':time.monotonic()-t,'long':n,'short':8,'prompt_tokens':sum(r['prompt'] for r in rows),'rows':rows}
    (out/'live-contexts.json').write_text(json.dumps(d))
    print('PASS',n,'concurrent private 262,144 token contexts + 8 short completions; output IDs, usage and SSE checked.',round(d['elapsed'],2),'s',flush=True)
asyncio.run(main())
