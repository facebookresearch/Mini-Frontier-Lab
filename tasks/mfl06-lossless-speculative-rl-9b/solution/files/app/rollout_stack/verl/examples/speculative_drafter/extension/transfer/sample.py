"""Collect proposal-error sketches on fresh stochastic responses to training prompts."""
import argparse,json,os,time
from pathlib import Path
def main():
 p=argparse.ArgumentParser();p.add_argument('model',type=Path);p.add_argument('requests',type=Path);p.add_argument('out',type=Path);p.add_argument('rank',type=int);p.add_argument('--parts',type=int,default=8);p.add_argument('--precision-from',type=Path);a=p.parse_args()
 os.environ['ECHO_RANK']=str(a.rank);os.environ['ECHO_TRAIN_DATA']=str(a.out)
 from vllm import LLM,SamplingParams
 rows=json.loads(a.requests.read_text())[a.rank::a.parts]
 precision={}
 if a.precision_from:
  spec=json.loads(a.precision_from.read_text())['speculative_config'] or {}
  precision={k:spec[k] for k in ('mtp_proposal_bits','mtp_native_bits') if k in spec}
 llm=LLM(model='/model-cache/base',dtype='bfloat16',max_model_len=22528,max_num_seqs=48,max_num_batched_tokens=22528,
   enable_chunked_prefill=True,enable_prefix_caching=False,gpu_memory_utilization=.6,seed=9371+a.rank,
   limit_mm_per_prompt={'image':0,'video':0},logprobs_mode='processed_logprobs',
   compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},
   speculative_config={**precision,'method':'mtp','model':str(a.model),'num_speculative_tokens':6,'draft_load_config':{'load_format':'safetensors'}})
 for i in range(0,len(rows),48):
  t=time.monotonic()
  res=llm.generate([{'prompt_token_ids':r['prompt_ids']} for r in rows[i:i+48]],SamplingParams(temperature=1.,top_p=1.,max_tokens=20480,logprobs=0,detokenize=False),use_tqdm=False)
  print('batch',i//48,len(res),sum(len(z.outputs[0].token_ids) for z in res),round(time.monotonic()-t,1),flush=True)
 llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
