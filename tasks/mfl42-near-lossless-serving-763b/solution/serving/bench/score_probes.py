"""Next-token distributions at matching original token contexts: no independent continuations."""
import asyncio,json,sys,os,random
from pathlib import Path
import aiohttp
sys.path.insert(0,'/app/traffic')
import replay
M="deepseek-ai/DeepSeek-V4.1-Flash-1017"
async def main(out):
    sem=asyncio.Semaphore(int(os.getenv("PROBE_CONC","16")))
    rng=random.Random(191)
    prompts=[]
    for kind,n in [('longdoc',18),('agentic',16),('reasoning',32)]:
        ss=replay.load_streams([f'/app/traffic/{kind}.jsonl.gz'])
        for si in rng.sample(range(len(ss)),n):
            s=ss[si]
            t=rng.randrange(len(s['turns']))
            p=replay.prompt_of(s,t)
            ids=s['turns'][t]['output_ids']
            for j in [0,min(len(ids),rng.randint(12,88))]:
                if not os.getenv('PROBE_KIND') or kind == os.getenv('PROBE_KIND'):
                    prompts.append((f'{kind}:{si}:{t}:{j}',p+ids[:j]))
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800)) as sess:
        async def get(name,p):
            body={'model':M,'prompt':p,'max_tokens':1,'temperature':0,'logprobs':20,'return_token_ids':True,'return_tokens_as_token_ids':True,'cache_salt':os.getenv('PROBE_SALT','quality-prefix') + (name if os.getenv('UNIQUE_SALT') else '')}
            async with sem, sess.post('http://localhost:8000/v1/completions',json=body) as resp:
                d=await resp.json()
                assert resp.status==200,(name,resp.status,str(d)[:350])
            c=d['choices'][0]
            return dict(name=name,n=len(p),token=c['token_ids'][0],tops=c['logprobs']['top_logprobs'][0])
        rows=await asyncio.gather(*(get(a,b) for a,b in prompts))
    Path(out).write_text('\n'.join(map(json.dumps,rows))+'\n')
    print('Checked',len(rows),'contexts; longest',max(x['n'] for x in rows))
asyncio.run(main(sys.argv[1]))
