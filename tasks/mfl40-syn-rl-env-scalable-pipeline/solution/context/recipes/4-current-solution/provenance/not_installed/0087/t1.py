import asyncio, aiohttp, time, sys, json
async def one(s, extra, tag):
    t=time.time()
    body={"model":"deepseek-v4-flash","messages":[{"role":"user","content":"Write a bash one-liner that counts unique IPs in an nginx access log. Answer briefly."}],"max_tokens":3000}
    body.update(extra)
    async with s.post('http://127.0.0.1:8002/v1/chat/completions', json=body) as r:
        j=await r.json()
    if 'usage' not in j: print(tag, 'ERR', str(j)[:300]); return
    m=j['choices'][0]['message']
    print(tag, j['usage']['completion_tokens'], j['usage'].get('completion_tokens_details'), round(time.time()-t,1), repr((m.get('content') or '')[:120]), 'R:', repr((m.get('reasoning') or m.get('reasoning_content') or '')[:80]))
async def main():
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=300)) as s:
        await asyncio.gather(one(s,{},'default'), one(s,{"reasoning_effort":"low"},'low'), one(s,{"reasoning_effort":"none"},'none'), one(s,{"chat_template_kwargs":{"reasoning_effort":"low"}},'ctk-low'), one(s,{"chat_template_kwargs":{"thinking":False}},'ctk-nothink'))
asyncio.run(main())
