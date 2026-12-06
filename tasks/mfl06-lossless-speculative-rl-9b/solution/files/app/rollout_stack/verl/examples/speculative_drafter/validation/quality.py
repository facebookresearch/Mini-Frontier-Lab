"""Independent full-length sampling from the supplied open, untrained base.
The data are public development problems and never enter a gradient step.
"""
import argparse,json,random,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('rank',type=int);p.add_argument('arm')
    p.add_argument('--parts',type=int,default=4)
    p.add_argument('--seed-offset',type=int,default=0,help='independent repeat of the same evaluation prompts')
    a=p.parse_args()
    from vllm import LLM,SamplingParams
    import pandas as pd
    from transformers import AutoTokenizer
    from verl.utils.reward_score.math_dapo import compute_score
    tok=AutoTokenizer.from_pretrained('/model-cache/base');rows=[]
    ds=pd.read_parquet('/app/tasks/dapo/dev.parquet');idx=list(range(len(ds)));random.Random(4732).shuffle(idx)
    for j in idx[:146]:
        r=ds.iloc[j];rows.append((f'dapo{j}',list(r['prompt']),str(r['reward_model']['ground_truth'])))
    for t in Path('/app/tasks/aime24/aime2024.jsonl').read_text().splitlines():
        r=json.loads(t);rows.append((r['id'],[dict(role='user',content=r['problem'])],r['answer']))
    rr=[(tag,pr,gt,k) for tag,pr,gt in rows for k in range(2)][a.rank::a.parts]
    prompts=[]
    for _,s,_,_ in rr:
        ids=tok.apply_chat_template(s,add_generation_prompt=True,tokenize=True)
        if hasattr(ids,'keys'):ids=ids['input_ids']
        prompts.append(dict(prompt_token_ids=list(ids)))
    on=(a.arm=='on')
    kw=dict(model='/model-cache/base',dtype='bfloat16',max_model_len=22528,max_num_seqs=48,max_num_batched_tokens=22528,
        gpu_memory_utilization=.6,enable_chunked_prefill=True,enable_prefix_caching=False,
        seed=1922+a.rank+71*on+a.seed_offset,limit_mm_per_prompt={'image':0,'video':0},logprobs_mode='processed_logprobs',
        compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'})
    if on:kw['speculative_config']=json.loads(Path('/app/rollout_stack/rollout.json').read_text())['speculative_config']
    llm=LLM(**kw);out=[]
    for i in range(0,len(prompts),48):
        g=llm.generate(prompts[i:i+48],SamplingParams(temperature=1.,max_tokens=20480,top_p=1.,logprobs=0),use_tqdm=False)
        for (tag,_,gt,k),result in zip(rr[i:i+48],g):
            z=result.outputs[0];r=compute_score(z.text,str(gt));out.append(dict(tag=tag,k=k,n=len(z.token_ids),correct=bool(r['acc'])))
    (a.out/f'quality_{a.arm}_{a.rank}.json').write_text(json.dumps(out))
    print('quality',a.arm,len(out),sum(r['correct'] for r in out),flush=True)
    llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
