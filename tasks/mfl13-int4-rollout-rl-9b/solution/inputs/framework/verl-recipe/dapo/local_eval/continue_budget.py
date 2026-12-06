"""Continue only the time-limited outputs of an unassisted BF16 evaluation, with no inserted tokens."""
import argparse,json,os,signal,statistics,subprocess,sys,time
from pathlib import Path

def worker(a):
    import importlib.util
    import numpy as np
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    from vllm import LLM,SamplingParams
    score_path=Path(__file__).resolve().parents[3]/'verl/verl/utils/reward_score/math_dapo.py'
    spec=importlib.util.spec_from_file_location('score',score_path)
    scoring=importlib.util.module_from_spec(spec);spec.loader.exec_module(scoring)
    initial=Path(a.initial);out=Path(a.out)
    old=json.loads((initial/'results.json').read_text());old_cap=old['cap'];assert old_cap<a.total_cap
    sources=len(list(initial.glob('capped*.npz')))
    lanes=len(a.devices.split(','))//sources
    assert lanes>=1
    source_rank=a.rank%sources; lane=a.rank//sources
    # Repartition existing samples only; the continuation seed depends on the
    # original problem index, not this worker's rank or batch.
    rows=[json.loads(l) for l in (initial/f'samples{source_rank}.jsonl').read_text().splitlines()][lane::lanes]
    assert all(r['dataset']=='heldout' and r['rep']==0 for r in rows)
    prompts=pq.read_table(a.heldout,columns=['prompt','reward_model']).to_pylist()
    tok=AutoTokenizer.from_pretrained('/model-cache/base')
    with np.load(initial/f'capped{source_rank}.npz',allow_pickle=False) as f:
        selected={r['index'] for r in rows}
        ids=f['indices']; keep=np.array([i in selected for i in ids],dtype=bool)
        indices=ids[keep].tolist();prefixes=f['token_ids'][keep]
    assert len(set(indices))==len(indices)==sum(not r['finished'] for r in rows)
    assert set(indices)=={r['index'] for r in rows if not r['finished']}
    assert prefixes.shape==(len(indices),old_cap)
    if indices:
        requests=[];params=[]
        for index,prefix in zip(indices,prefixes,strict=True):
            ids=tok.apply_chat_template(prompts[index]['prompt'],tokenize=True,add_generation_prompt=True,return_dict=False)
            assert ids[-2:]==[248068,198] and len(ids)<=2048
            requests.append({'prompt_token_ids':ids+prefix.tolist()})
            params.append(SamplingParams(temperature=old['temp'],top_p=old['top_p'],top_k=-1,
                seed=a.seed+index*104729,max_tokens=a.total_cap-old_cap,skip_special_tokens=True,detokenize=True))
        llm=LLM(model=a.model,tokenizer='/model-cache/base',dtype='bfloat16',trust_remote_code=False,
            max_model_len=a.total_cap+2048,tensor_parallel_size=1,gpu_memory_utilization=.83,max_num_seqs=a.max_num_seqs,
            max_num_batched_tokens=8192,enable_prefix_caching=False,enable_chunked_prefill=True,
            limit_mm_per_prompt={'image':0,'video':0},disable_log_stats=True,seed=999)
        generated=llm.generate(requests,params,use_tqdm=True)
        by_idx={r['index']:r for r in rows}
        for index,pre,res in zip(indices,prefixes,generated,strict=True):
            row=by_idx[index];assert not row['finished'] and row['n_tokens']==old_cap
            c=res.outputs[0];tokens=pre.tolist()+list(c.token_ids);assert len(tokens)<=a.total_cap
            txt=tok.decode(tokens,skip_special_tokens=True)
            visible=txt.rpartition('</think>')[2];closed='</think>' in txt
            gt=str(prompts[index]['reward_model']['ground_truth']);assert row['gt']==gt
            ans=scoring.compute_score(visible,gt)
            row.update(n_tokens=len(tokens),closed=closed,finished=c.finish_reason=='stop',acc=bool(closed and ans['acc']),
                       pred=ans['pred'],weak_acc=bool(scoring.compute_score(txt,gt)['acc']),
                       close_after=tokens.index(248069) if 248069 in tokens else None)
    with (out/f'samples{a.rank}.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('model');p.add_argument('initial');p.add_argument('out');p.add_argument('--heldout',required=True)
    p.add_argument('--max-num-seqs',type=int,default=64)
    p.add_argument('--total-cap',type=int,default=32768);p.add_argument('--seed',type=int,default=9140485)
    p.add_argument('--devices',default='0,1,2,3');p.add_argument('--rank',type=int,default=-1)
    a=p.parse_args();out=Path(a.out);out.mkdir(exist_ok=True,parents=True);devices=a.devices.split(',')
    if a.rank>=0:return worker(a)
    initial=Path(a.initial);old=json.loads((initial/'results.json').read_text())
    assert len(devices)%len(list(initial.glob('capped*.npz')))==0
    from local_shards import run_shards
    run_shards(a,devices)
    def read(d):
        return {r['index']:r for f in d.glob('samples*.jsonl') for l in f.read_text().splitlines() for r in [json.loads(l)]}
    prev=read(initial);curr=read(out)
    assert curr.keys()==prev.keys() and len(curr)==old['samples']['heldout']['n']
    assert all(curr[i]==r for i,r in prev.items() if r['finished'])
    k=sum(r['acc'] for r in curr.values());n=len(curr)
    result=dict(model=a.model,worker_count=len(devices),max_num_seqs=a.max_num_seqs,cap=a.total_cap,top_p=old['top_p'],temp=old['temp'],prefix_cap=old['cap'],
        extended=sum(not r['finished'] for r in prev.values()),new_correct=sum(r['acc'] and not prev[i]['acc'] for i,r in curr.items()),
        lost_correct=sum(prev[i]['acc'] and not r['acc'] for i,r in curr.items()),samples={'heldout':
        dict(n=n,k=k,acc=k/n,finish=statistics.mean(r['finished'] for r in curr.values()),
             mean_tokens=statistics.mean(r['n_tokens'] for r in curr.values()))})
    (out/'results.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
if __name__=='__main__':main()
