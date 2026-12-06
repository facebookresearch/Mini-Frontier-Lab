"""Rollouts and aligned rejected-branch activations. All generations use the open base model."""
import argparse,json,os,time
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('requests');p.add_argument('out',type=Path);p.add_argument('rank',type=int)
    p.add_argument('--replicas',type=int,default=8);p.add_argument('--batches',type=int,default=4);p.add_argument('--depth',type=int,default=6);a=p.parse_args()
    from vllm import LLM,SamplingParams
    req=json.loads(Path(a.requests).read_text())[a.rank::a.replicas]
    a.out.mkdir(exist_ok=True,parents=True)
    os.environ['HINT_REPLICA']=str(a.rank);os.environ['HINT_OUT']=str(a.out)
    llm=LLM(model='/model-cache/base',dtype='bfloat16',max_model_len=22528,max_num_seqs=48,
            max_num_batched_tokens=22528,gpu_memory_utilization=.6,enable_prefix_caching=False,
            limit_mm_per_prompt={'image':0,'video':0},logprobs_mode='processed_logprobs',
            compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},
            speculative_config={'method':'mtp','model':a.checkpoint,'num_speculative_tokens':a.depth,'draft_load_config':{'load_format':'safetensors'}},seed=761+a.rank)
    for i in range((len(req)+47)//48):
        rows=req[i*48:(i+1)*48];st=time.monotonic()
        oo=llm.generate([{'prompt_token_ids':r['prompt_ids']} for r in rows],[SamplingParams(temperature=1.,max_tokens=r.get("max_new",20480),logprobs=0,detokenize=False) for r in rows],use_tqdm=False)
        rr=[dict(**r,request=int(o.request_id),output_ids=list(o.outputs[0].token_ids),finish_reason=o.outputs[0].finish_reason) for r,o in zip(rows,oo)]
        dst=a.out/f'rep{a.rank}_b{i}.json';dst.write_text(json.dumps({'rows':rr},separators=(',',':')))
        print('batch',i,round(time.monotonic()-st,2),sum(len(r['output_ids']) for r in rr),flush=True)
    llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
