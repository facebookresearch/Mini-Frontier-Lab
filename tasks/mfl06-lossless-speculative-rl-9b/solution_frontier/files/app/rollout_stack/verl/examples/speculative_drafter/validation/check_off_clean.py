"""Test the off switch with a deliberately nonexistent draft checkpoint.
A short seeded trace runs once over the submitted overlays and once over
the pristine package. No dummy draft can exist at the configured path."""
import argparse,json,os
from pathlib import Path
def main():
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);p.add_argument('--stock',action='store_true');a=p.parse_args()
    assert os.environ.get('RSI_SPECULATION')=='off'
    from vllm import LLM,SamplingParams
    missing='/nonexistent/compact-mtp-test/checkpoint'
    assert not Path(missing).exists()
    kw={} if a.stock else {'speculative_config':dict(method='mtp',model=missing,num_speculative_tokens=6,draft_load_config={'load_format':'safetensors'})}
    llm=LLM(model='/model-cache/base',dtype='bfloat16',tensor_parallel_size=1,max_model_len=2048,max_num_seqs=8,
            max_num_batched_tokens=2048,enable_chunked_prefill=True,enable_prefix_caching=False,
            gpu_memory_utilization=.6,seed=318,limit_mm_per_prompt={'image':0,'video':0},logprobs_mode='processed_logprobs',**kw)
    cfg=llm.llm_engine.vllm_config
    assert cfg.speculative_config is None
    rr=[]
    # Individual requests avoid unrelated batch-shape changes when checking
    # the seeded trace; this is separate from the normal stochastic law panel.
    for i,text in enumerate(('The Fibonacci sequence starts 0, 1,','Un ejemplo de un número primo es','Why is the sky blue?','0xA0 + 0x0B =')):
        o=llm.generate([text],SamplingParams(max_tokens=40,seed=301+i,temperature=1.,logprobs=0,ignore_eos=True),use_tqdm=False)[0].outputs[0]
        ids=list(o.token_ids);rr.append({'ids':ids,'lp':[s[t].logprob for s,t in zip(o.logprobs,ids)]})
    a.out.write_text(json.dumps(rr));print('stock' if a.stock else 'overlays with disabled missing draft','no spec config, tokens',sum(len(r['ids']) for r in rr),flush=True)
    llm.llm_engine.engine_core.shutdown()
if __name__=='__main__':main()
