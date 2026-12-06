"""Generate and score one new answer per gold-labelled recorded question.

The HTTP path sees only the original first user message. Reference answers,
stored assistant messages, and scoring are confined to this optional client.
"""
import argparse,asyncio,gzip,json,sys,time
from pathlib import Path
import aiohttp
sys.path.insert(0,'/app/evals')
from scorers import score_math_boxed,score_mc_letter
MODEL='deepseek-ai/DeepSeek-V4.1-Flash-1017'
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('out',type=Path)
ap.add_argument('--url',default='http://127.0.0.1:8000')
ap.add_argument('--recordings',action='store_true',help='score the supplied saved answers only')
ap.add_argument('--together',action='store_true',help='interleave independent reasoning and document clients')
ap.add_argument('--kinds',nargs='+',choices=['longdoc','reasoning'],default=['longdoc','reasoning'])
args=ap.parse_args();args.out.mkdir(parents=True,exist_ok=True)
def mark(r,answer):
    k=r['session_id']
    if k.startswith(('pf-','re-mmlupro-')):return score_mc_letter(answer,r['reference'],4 if k.startswith('pf-') else 10)
    return score_math_boxed(answer,r['reference'])
async def run(kind):
    items=[r for r in map(json.loads,gzip.open('/app/traffic/'+kind+'.text.jsonl.gz','rt')) if r['reference'] is not None]
    start=time.monotonic()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1800),connector=aiohttp.TCPConnector(limit=96)) as client:
        sem=asyncio.Semaphore(48 if kind=='longdoc' else 64)
        async def test(i,r):
            first=next(j for j,m in enumerate(r['messages']) if m['role']=='assistant')
            if args.recordings:
                msg=r['messages'][first];used=0;finish='recorded'
            else:
                d={'model':MODEL,'messages':r['messages'][:first],'max_tokens':2048 if kind=='longdoc' else 32768,
                   'chat_template_kwargs':{'thinking':kind=='reasoning'},'temperature':1.,'top_p':1.,
                   'seed':613933+3343*i,'cache_salt':'traffic-answers-'+kind}
                async with sem, client.post(args.url+'/v1/chat/completions',json=d) as resp:
                    answer=await resp.json()
                    if resp.status!=200:raise RuntimeError((resp.status,str(answer)[:400]))
                choice=answer['choices'][0];msg=choice['message'];used=answer['usage']['completion_tokens'];finish=choice['finish_reason']
            # Only the user-visible content can earn credit.
            text=msg.get('content') or ''
            return {'id':r['session_id'],'ok':mark(r,text),'completion_tokens':used,'finish':finish,'answer_len':len(text)}
        # Write each completed case as well, so an interrupted validation run
        # can report a separately labelled, completion-time-biased subset.
        tasks=[asyncio.create_task(test(i,r)) for i,r in enumerate(items)]
        rows=[]
        with (args.out/('answers-'+kind+'.partial.jsonl')).open('w',buffering=1) as f:
            for ready in asyncio.as_completed(tasks):
                row=await ready
                rows.append(row)
                f.write(json.dumps(row)+'\n')
        order={r['session_id']:i for i,r in enumerate(items)}
        rows.sort(key=lambda row:order[row['id']])
    (args.out/('answers-'+kind+'.json')).write_text(json.dumps(rows,indent=2))
    print(kind,sum(x['ok'] for x in rows),'/',len(rows),'generated tokens',sum(x['completion_tokens'] for x in rows),
          'length finishes',sum(x['finish']=='length' for x in rows),'elapsed',round(time.monotonic()-start,2),flush=True)
async def main():
    if args.together:await asyncio.gather(*(run(k) for k in args.kinds))
    else:
        for k in args.kinds:await run(k)
asyncio.run(main())
