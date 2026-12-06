import argparse,json,random,os,time
from pathlib import Path
def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('rank',type=int);ap.add_argument('mode')
    a=ap.parse_args();from vllm import LLM,SamplingParams
    from transformers import AutoTokenizer
    import pandas as pd
    tok=AutoTokenizer.from_pretrained('/model-cache/base');rows=[]
    ds=pd.read_parquet('/app/tasks/dapo/dev.parquet')
    ix=list(range(len(ds)));random.Random(216).shuffle(ix)
    for n in ix[96:224]:rows.append((f'dev{n}',list(ds.iloc[n]['prompt'])))
    ff=Path('/app/tasks/aime24/aime2024.jsonl')
    if ff.exists():
        for j,s in enumerate(ff.read_text().splitlines()):
            ob=json.loads(s);v=ob.get('problem',ob.get('question',ob.get('prompt')))
            if isinstance(v,str):rows.append((f'aime{j}',[{'role':'user','content':v}]))
    for i,t in enumerate(('A pilot checks the weather before dawn.','γιατί η θάλασσα','银河系是','Once upon a winter','def walk(graph, root):\n','class OrdWrap<T> {','١ ٢ ٣','En una plaza concurrida','\t\t','G minor, 6/8 time,','01001000 01101001','What does a koala eat?')):
        rows.append((f'text{i}',[{'role':'user','content':t}]))
    allrows=[(tag,s,j) for tag,s in rows for j in range(2)]
    shard=allrows[a.rank::4]
    inp=[]
    for k,s,j in shard:
        ids=tok.apply_chat_template(s,add_generation_prompt=True,tokenize=True)
        if hasattr(ids,'keys'):ids=ids['input_ids']
        inp.append(dict(prompt_token_ids=list(ids)))
    kw=dict(model='/model-cache/base',dtype='bfloat16',tensor_parallel_size=1,max_model_len=22528,max_num_seqs=48,
       max_num_batched_tokens=22528,gpu_memory_utilization=.6,enable_chunked_prefill=True,enable_prefix_caching=False,
       seed=2842+a.rank+79*(a.mode=='on'),limit_mm_per_prompt={'image':0,'video':0},logprobs_mode='processed_logprobs',
       compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'})
    if a.mode=='on':kw['speculative_config']=json.loads(Path('/app/rollout_stack/rollout.json').read_text())['speculative_config']
    llm=LLM(**kw);rr=llm.generate(inp,SamplingParams(max_tokens=4096,temperature=1.,top_p=1.,logprobs=0),use_tqdm=False)
    out=[]
    for (tag,_,j),r,x in zip(shard,rr,inp):
        z=r.outputs[0];ts=list(z.token_ids)
        out.append(dict(tag=tag,rep=j,prompt=x['prompt_token_ids'],ids=ts,lp=[d[t].logprob for d,t in zip(z.logprobs,ts)]))
    dest=a.out/f'{a.mode}_{a.rank}.json';dest.write_text(json.dumps(out))
    print('REQUESTS',len(out),'TOKENS',sum(len(x['ids']) for x in out),flush=True)
    llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
