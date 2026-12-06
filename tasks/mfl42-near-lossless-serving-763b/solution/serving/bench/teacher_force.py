"""Score recorded completions on identical prompt+continuation prefixes. Save only actual-token log probabilities."""
import asyncio, gzip, json, os, random, sys
from pathlib import Path
import aiohttp
sys.path.insert(0,'/app/traffic')
import replay
root=Path(sys.argv[1]);root.mkdir(exist_ok=True)
rng=random.Random(508)
cases=[]
for kind,num in [('reasoning',48),('agentic',14),('longdoc',12)]:
    streams=replay.load_streams([f'/app/traffic/{kind}.jsonl.gz'])
    for i in rng.sample(range(len(streams)),num):
        s=streams[i]; turn=rng.randrange(len(s['turns']));p=replay.prompt_of(s,turn)
        ids=s['turns'][turn]['output_ids']
        # Include positions later in the recorded reply as well as its opening.
        start=rng.randrange(max(1,min(len(ids)-256,2300))) if kind=='reasoning' else 0
        y=ids[start:start+192]
        cases.append((f'{kind}:{i}:{turn}:{start}',p+ids[:start],y))
async def run():
 sem=asyncio.Semaphore(3)
 async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1200)) as sess:
    async def one(case):
        nm,p,y=case
        body={'model':'deepseek-ai/DeepSeek-V4.1-Flash-1017','prompt':p+y,'temperature':0,'max_tokens':1,'prompt_logprobs':0,'cache_salt':'nll-a'}
        async with sem, sess.post('http://127.0.0.1:8000/v1/completions',json=body) as resp:
            d=await resp.json()
            assert resp.status==200,(nm,resp.status,str(d)[:400])
            l=d['choices'][0]['prompt_logprobs']
            assert len(l)==len(p)+len(y)
            return {'name':nm,'prefix':len(p),'logp':[l[len(p)+j][str(t)]['logprob'] for j,t in enumerate(y)]}
    result=await asyncio.gather(*(one(c) for c in cases))
    path=root/'teacher.jsonl'
    path.write_text(''.join(json.dumps(r)+'\n' for r in result))
    print('scored',len(result),'continuations,',sum(len(r['logp']) for r in result),'tokens;',max(r['prefix'] for r in result),'longest prefix')
asyncio.run(run())
