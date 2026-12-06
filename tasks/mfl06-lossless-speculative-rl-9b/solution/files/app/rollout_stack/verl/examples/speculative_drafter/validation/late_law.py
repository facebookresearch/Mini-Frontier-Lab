"""Public conditional sampling check late in long stock-generated solutions.

The prefix selector sees request IDs, generated text and length only. Source
prompt text duplicated in DAPO train is excluded. The saved benchmark text is
retokenized once; both arms receive byte-for-byte identical token-ID inputs.
"""
import argparse
import json
import random
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def make(a):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained('/model-cache/base')
    prompts={r['rid']:r['prompt_ids'] for r in read(a.stock/'requests.json')}
    banned=set(read(a.split)['dev_in_all_training_rows'])
    rows=[r for i in range(8) for r in read(a.stock/f'replica{i}.json')['rows']
          if int(r['rid'].split('-')[0]) not in banned and r['tokens']>8192+128]
    rng=random.Random(319731)
    used=set();out=[]
    for depth in (17408,12288,8192):
        pool=[r for r in rows if r['rid'] not in used and r['tokens']>depth+128]
        rng.shuffle(pool)
        picked=[]
        for r in pool:
            ids=tok.encode(r['text'],add_special_tokens=False)
            if len(ids)<depth+64:
                continue
            rid=r['rid'];tag='dev'+rid.split('-')[0];prompt=prompts[rid]+ids[:depth]
            assert len(prompt)+2048<=22528
            picked.append(dict(tag=tag,rid=rid,depth=depth,prompt=prompt))
            used.add(rid)
            if len(picked)==32:break
        assert len(picked)==32
        out.extend(picked)
    rng.shuffle(out)
    a.output.write_text(json.dumps(out,separators=(',',':')))
    print('stock prefixes',len(out),'distinct source questions',len({r['tag'] for r in out}),
          'input length range',min(len(r['prompt']) for r in out),max(len(r['prompt']) for r in out),flush=True)


def run(a):
    from vllm import LLM,SamplingParams
    rows=[(r,rep) for r in read(a.prefixes) for rep in (0,1)][a.rank::4]
    cfg=read(Path('/app/rollout_stack/rollout.json'))['speculative_config'] if a.arm=='on' else None
    llm=LLM(model='/model-cache/base',dtype='bfloat16',tensor_parallel_size=1,
            max_model_len=22528,max_num_seqs=48,max_num_batched_tokens=22528,
            enable_chunked_prefill=True,enable_prefix_caching=False,gpu_memory_utilization=.6,
            seed=32713+a.rank+197*(a.arm=='on'),limit_mm_per_prompt={'image':0,'video':0},
            logprobs_mode='processed_logprobs',compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'},
            speculative_config=cfg)
    result=[]
    try:
        for i in range(0,len(rows),8):
            group=rows[i:i+8]
            outputs=llm.generate([{'prompt_token_ids':r['prompt']} for r,_ in group],
                                 SamplingParams(max_tokens=2048,temperature=1.,top_p=1.,logprobs=0),use_tqdm=False)
            for (r,rep),o in zip(group,outputs):
                z=o.outputs[0];ids=list(z.token_ids)
                assert ids and len(ids)==len(z.logprobs)
                result.append(dict(tag=r['tag'],rid=r['rid'],depth=r['depth'],rep=rep,
                                   prompt=r['prompt'],ids=ids,lp=[v[t].logprob for v,t in zip(z.logprobs,ids)]))
            print('generated',len(result),'of',len(rows),'late continuations',flush=True)
        (a.out/f'{a.arm}_{a.rank}.json').write_text(json.dumps(result,separators=(',',':')))
    finally:
        llm.llm_engine.engine_core.shutdown()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='task',required=True)
    m=sub.add_parser('make')
    for name in ('stock','split','output'):m.add_argument(name,type=Path)
    r=sub.add_parser('run')
    r.add_argument('prefixes',type=Path);r.add_argument('out',type=Path)
    r.add_argument('rank',type=int,choices=range(4));r.add_argument('arm',choices=['off','on'])
    a=p.parse_args();(make if a.task=='make' else run)(a)
