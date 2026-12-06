from pathlib import Path
import argparse,math,json,numpy as np
from vllm import LLM,SamplingParams
from law_logits import KnownLaw

from worker_prompts import test_prefixes

def main():
 ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('--stock',action='store_true');ap.add_argument('--builtin',action='store_true');a=ap.parse_args()
 kw=dict(model='/model-cache/base',dtype='bfloat16',tensor_parallel_size=1,max_model_len=22528,max_num_seqs=48,
         max_num_batched_tokens=22528,logprobs_mode='processed_logprobs',enable_prefix_caching=False,
         gpu_memory_utilization=.6,limit_mm_per_prompt={'image':0,'video':0},seed=409,
         compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},logits_processors=[] if a.builtin else [KnownLaw])
 if not a.stock:kw.update(speculative_config=json.loads(Path('/app/rollout_stack/rollout.json').read_text())['speculative_config'])
 llm=LLM(**kw)
 ids=[r for r in (19,20,21,22)]
 pr=[{'prompt_token_ids':p[:i%29+1]} for i,p in enumerate(test_prefixes()[:32])]
 temp=[.87 if i%2 else 1.35 for i in range(len(pr))]
 def count(i):return 96+(i%8)*17
 pp=[SamplingParams(temperature=t,max_tokens=count(i),top_k=4,logprobs=4,ignore_eos=True,detokenize=False,
                    extra_args={'law_tokens':ids}) for i,t in enumerate(temp)]
 if a.builtin:
  # Start with the normal verifier and then activate stock processors across
  # mixed shapes. The drafter must not retain stale probabilities or counts.
  llm.generate(pr,[SamplingParams(temperature=1.,max_tokens=20+j%8,ignore_eos=True,logprobs=0) for j in range(len(pr))],use_tqdm=False)
  residual=np.zeros(4);var=np.ones(4);err=0.;n=0
 else:
  rt=llm.generate(pr,pp,use_tqdm=False)
  residual=np.zeros(4);var=np.zeros(4);err=0.;n=0
  for prompt,out,t in zip(pr,rt,temp):
   x=out.outputs[0];last=len(prompt['prompt_token_ids'])%4
   for i,(token,ls) in enumerate(zip(x.token_ids,x.logprobs)):
    assert token in ids
    shift=(last+i)%4;z=np.array([(0.,.9,-1.6,.3)[(k+shift)%4] for k in range(4)],np.float64)/t
    p=np.exp(z);p/=p.sum();obs=np.array([int(token==k) for k in ids])
    residual+=obs-p;var+=p*(1-p);last=ids.index(token);n+=1
    err=max(err,max(abs(ls[k].logprob-math.log(p[j])) for j,k in enumerate(ids)))
  assert err<2.e-5,(n,err)
  if max(abs(residual/np.sqrt(var)))>5:raise RuntimeError(str(residual/np.sqrt(var)))
 # Separately force a different token in every request via the stock bias
 # processor. No unsupported per-request transformation may silently disappear.
 pp=[SamplingParams(temperature=1.,logit_bias={ids[i%4]:100.},min_p=.99,
                    max_tokens=15+i%5,ignore_eos=True,logprobs=0,detokenize=False) for i in range(len(pr))]
 biased=llm.generate(pr,pp,use_tqdm=False);n_bias=0
 for i,out in enumerate(biased):
    c=out.outputs[0];assert all(t==ids[i%4] for t in c.token_ids);n_bias+=len(c.token_ids)
 if a.builtin:
  pp=[SamplingParams(temperature=.91 if i%2 else 1.,
          allowed_token_ids=[ids[i%4]], max_tokens=28+i%11,ignore_eos=True,logprobs=0,
          seed=819+i if i%3==0 else None) if i%2==0 else
      SamplingParams(temperature=1.,max_tokens=29+i%7,ignore_eos=True,logprobs=0)
      for i in range(len(pr))]
  result=llm.generate(pr,pp,use_tqdm=False)
  for i,row in enumerate(result):
    if i%2==0:
      z=row.outputs[0];assert list(z.token_ids)==[ids[i%4]]*len(z.token_ids) and len(z.token_ids)==pp[i].max_tokens
      assert max(abs(d[t].logprob) for d,t in zip(z.logprobs,z.token_ids))<1.e-6
  print('verified mixed ordinary and allowed-only requests',len(result),flush=True)
 data=dict(tokens=n,maximum_absolute_logprob_error=err,cell_z=(residual/np.sqrt(var)).tolist(),biased_tokens=n_bias)
 print('CONTROL_RESULTS',json.dumps(data),flush=True);a.out.write_text(json.dumps(data,indent=1));llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
