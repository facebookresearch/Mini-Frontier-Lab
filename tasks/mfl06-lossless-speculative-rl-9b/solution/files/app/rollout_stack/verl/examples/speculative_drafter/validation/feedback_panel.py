"""One member of a paired, full-length train-holdout panel. Offline tuning only."""
import argparse,gc,json,os,random,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path);p.add_argument('out',type=Path);p.add_argument('pair',type=int);p.add_argument('--panels',type=int,default=2)
    a=p.parse_args();a.out.mkdir(exist_ok=True,parents=True)
    import pandas as pd
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    cfg=json.loads(Path('/app/rollout_stack/rollout.json').read_text())['speculative_config']
    cfg.update(model=str(a.model))
    ds=pd.read_parquet('/app/tasks/dapo/train.parquet');tok=AutoTokenizer.from_pretrained('/model-cache/base')
    fold=[i for i in range(len(ds)) if i%53==0];random.Random(74891).shuffle(fold)
    group=fold[a.pair*48:(a.pair+1)*48]
    req=[]
    for k in group:
     ids=tok.apply_chat_template(list(ds.iloc[k]['prompt']),add_generation_prompt=True,tokenize=True)
     if hasattr(ids,'keys'):ids=ids['input_ids']
     req.append({'prompt_token_ids':list(ids)})
    eng=LLM(model='/model-cache/base',dtype='bfloat16',max_model_len=22528,max_num_seqs=48,max_num_batched_tokens=22528,
      enable_prefix_caching=False,enable_chunked_prefill=True,gpu_memory_utilization=.6,
      limit_mm_per_prompt={'image':0,'video':0},seed=1529+a.pair,logprobs_mode='processed_logprobs',
      compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},disable_log_stats=False,speculative_config=cfg)
    def counts():return {m.name:m.value for m in eng.get_metrics() if 'spec_decode' in m.name and isinstance(getattr(m,'value',None),(int,float))}
    eng.generate(req[:2],SamplingParams(max_tokens=31,temperature=1.,logprobs=0,detokenize=False),use_tqdm=False)
    for panel in range(a.panels):
     m=counts();t=time.monotonic()
     z=eng.generate(req,SamplingParams(max_tokens=20480,temperature=1.,top_p=1.,logprobs=0,detokenize=False),use_tqdm=False)
     dt=time.monotonic()-t;sc={k:v-m.get(k,0) for k,v in counts().items()};length=[len(r.outputs[0].token_ids) for r in z]
     row=dict(pair=a.pair,repeat=panel,seconds=dt,nt=sum(length),tokens_s=sum(length)/dt,cap=length.count(20480),lengths=length,
              span=1+sc['vllm:spec_decode_num_accepted_tokens']/sc['vllm:spec_decode_num_drafts'],metrics=sc)
     (a.out/f'panel{panel}.json').write_text(json.dumps(row));print('PANEL',row['seconds'],row['nt'],row['tokens_s'],row['span'],flush=True);del z;gc.collect()
    eng.llm_engine.engine_core.shutdown()

if __name__ == '__main__':
    main()
