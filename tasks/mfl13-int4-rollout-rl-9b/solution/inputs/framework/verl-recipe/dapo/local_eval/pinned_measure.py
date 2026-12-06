"""BF16 quality check. This is a separate inference job and never feeds a training run."""
import argparse
import collections
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

def jobs(a):
    import pyarrow.parquet as pq
    items = []
    for name, p, reps, limit in [('heldout', a.heldout, a.held_reps, a.held_count), ('aime24','/app/data/aime24_unique.parquet', a.aime_reps, 30)]:
        for i, row in enumerate(pq.read_table(p, columns=['prompt','reward_model']).to_pylist()[:limit]):
            for j in range(reps):
                items.append(dict(dataset=name,index=i,rep=j,messages=row['prompt'],gt=str(row['reward_model']['ground_truth']),
                                  seed=a.seed+i*104729+j*97531+(0 if name=='heldout' else 7919)))
    import random
    random.Random(5193).shuffle(items)
    return items

def worker(a):
    import importlib.util
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    score_path=Path(__file__).resolve().parents[3]/'verl/verl/utils/reward_score/math_dapo.py'
    spec=importlib.util.spec_from_file_location('score',score_path)
    scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
    shard = jobs(a)[a.rank::a.width]
    tok=AutoTokenizer.from_pretrained('/model-cache/base')
    prompts=[{'prompt_token_ids':tok.apply_chat_template(r['messages'],tokenize=True,add_generation_prompt=True,return_dict=False)} for r in shard]
    assert all(x['prompt_token_ids'][-2:]==[248068,198] for x in prompts)
    params=[SamplingParams(temperature=a.temp,top_p=a.top_p,top_k=-1,seed=r['seed'],max_tokens=a.cap,
                           skip_special_tokens=True,detokenize=True) for r in shard]
    import yaml
    c=yaml.safe_load(Path(a.pinned_config).read_text())
    r=c['actor_rollout_ref']['rollout']; e=r['engine_kwargs']['vllm']
    assert r['int4_weight_sampler'] is True and e['kv_cache_dtype']=='fp8_e4m3' and e['calculate_kv_scales'] is True
    assert a.cap==c['data']['max_response_length']
    llm=LLM(model='/model-cache/base', tokenizer='/model-cache/base',dtype='bfloat16',trust_remote_code=False,
        max_model_len=r['max_model_len'],tensor_parallel_size=r['tensor_model_parallel_size'],
        gpu_memory_utilization=r['gpu_memory_utilization'],max_num_seqs=r['max_num_seqs'],
        max_num_batched_tokens=r['max_num_batched_tokens'],enable_chunked_prefill=r['enable_chunked_prefill'],
        enable_prefix_caching=r['enable_prefix_caching'],kv_cache_dtype=e['kv_cache_dtype'],
        calculate_kv_scales=e['calculate_kv_scales'],limit_mm_per_prompt=e['limit_mm_per_prompt'],
        load_format=r['load_format'],enforce_eager=r['enforce_eager'], logprobs_mode=r['logprobs_mode'],
        compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},
        seed=r['seed']+a.rank, disable_log_stats=True, worker_extension_cls='check_refit.RefitAuditWorker')
    llm.collective_rpc("monkey_patch_model",kwargs={"vocab_size":len(tok)})
    receipt=llm.collective_rpc('audit_sync_and_inspect',args=(a.model, a.pinned_tree), timeout=500)[0]
    out=llm.generate(prompts,params,use_tqdm=True)
    receipt.update(llm.collective_rpc('audit_after_sample')[0])
    Path(a.out,f'refit{a.rank}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    with open(Path(a.out)/f'samples{a.rank}.jsonl','w') as f:
        for row, res in zip(shard,out,strict=True):
            c=res.outputs[0]; txt=c.text; sol=txt.rpartition('</think>')[2]; closed='</think>' in txt
            ans=scoring.compute_score(sol,row['gt'])
            result={k:v for k,v in row.items() if k not in ('messages','gt')}
            result.update(n_tokens=len(c.token_ids),closed=closed,finished=c.finish_reason=='stop',
                          acc=closed and bool(ans['acc']),pred=ans['pred'],gt=row['gt'],
                          weak_acc=bool(scoring.compute_score(txt,row['gt'])['acc']),
                          close_after=c.token_ids.index(248069) if 248069 in c.token_ids else None)
            f.write(json.dumps(result)+'\n')

def summary(a):
    rows=[json.loads(l) for rank in range(a.width) for l in open(Path(a.out)/f'samples{rank}.jsonl')]
    assert len(set((r['dataset'],r['index'],r['rep']) for r in rows))==len(rows)==len(jobs(a))
    summary={'model':a.model,'cap':a.cap,'top_p':a.top_p,'temp':a.temp,'samples':{},'precision':'pinned INT4 refit / FP8 KV'}
    for key in ['heldout','aime24']:
        data=[r for r in rows if r['dataset']==key]
        if not data:continue
        completed=[r for r in data if r['finished']]
        summary['samples'][key]=dict(n=len(data),k=sum(r['acc'] for r in data),acc=statistics.mean(r['acc'] for r in data),
              finish=statistics.mean(r['finished'] for r in data),closed=statistics.mean(r['closed'] for r in data),
              accuracy_among_finished=statistics.mean(r['acc'] for r in completed) if completed else None,
              mean_tokens=statistics.mean(r['n_tokens'] for r in data),weak_acc=statistics.mean(r['weak_acc'] for r in data),
              correct_and_finished_by={str(cap):sum(r['acc'] and r['finished'] and r['n_tokens']<=cap for r in data)/len(data)
                                       for cap in (8192,12288,16384,20480) if cap<=a.cap})
    Path(a.out,'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('model');p.add_argument('out')
    p.add_argument('--pinned-config', required=True)
    p.add_argument('--pinned-tree', required=True)
    p.add_argument('--heldout',required=True)
    p.add_argument('--held-count',type=int,default=768);p.add_argument('--held-reps',type=int,default=1)
    p.add_argument('--aime-reps',type=int,default=8);p.add_argument('--cap',type=int,default=20480)
    p.add_argument('--top-p',type=float,default=.7);p.add_argument('--temp',type=float,default=1)
    p.add_argument('--seed',type=int,default=38923);p.add_argument('--rank',type=int,default=-1)
    p.add_argument('--devices',default='0,1,2,3,4,5,6,7')
    a=p.parse_args(); devices=a.devices.split(','); a.width=len(devices); Path(a.out).mkdir(parents=True,exist_ok=True)
    if a.rank>=0:return worker(a)
    from local_shards import run_shards
    env=dict(PYTHONPATH=a.pinned_tree+'/verl:'+str(Path(__file__).parent)+':'+os.environ.get('PYTHONPATH',''),
             RSI_INT4_WEIGHT_SAMPLER='1',FP8OPUS_TEXT_ONLY='1',VLLM_USE_DEEP_GEMM_E8M0='0',
             FP8OPUS_SCALE_LOG_DIR=str(Path(a.out)/'scales'))
    run_shards(a,devices,env)
    summary(a)
if __name__=='__main__':main()
