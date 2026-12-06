"""Compare proposal engines on equal amounts of output work at five rollout occupancies.

With a fresh local drafter build, 'make' takes real prefixes from the stock
wave's held-out training rows. 'run' writes times for one shard. Running two
engines on identical shards with matched seeds eliminates response-length
variation while still requiring each engine to draw every token at T=1.
"""
import argparse
import gc
import json
import math
import random
import time
from pathlib import Path
from statistics import fmean


def make(work, out, fold=0):
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError('choose an empty prefix-case directory')
    records = []
    for file in sorted((work/'data/trajectories').glob('rep*_b*.json')):
        rows = json.loads(file.read_text())['rows']
        records.extend(r for r in rows if int(r['rid'].split('-')[0]) % 53 == fold)
    layout = [(48, 0, 1280), (28, 5120, 1280), (12, 10880, 1280),
              (4, 16000, 1280), (1, 18400, 2560)]
    for group in range(4):
        cases = []
        for repeat in range(2):
            for j,(batch,context,count) in enumerate(layout):
                rng = random.Random(69187 + 17021*fold + 1013*group + 127*repeat + j)
                pool = [r for r in records if len(r['output_ids']) >= context + 64
                        and len(r['prompt_ids']) + context + count + 64 < 22528]
                selected = rng.sample(pool, batch)
                prompts = [r['prompt_ids'] + r['output_ids'][:max(0, context+rng.randint(-48,48)) if context else 0]
                           for r in selected]
                cases.append(dict(group=group, repeat=repeat, batch=batch, context=context,
                                  count=count, prompts=prompts))
        (out/f'{group}.json').write_text(json.dumps(cases,separators=(',',':')))


def run(cases_path, config_path, out):
    from vllm import LLM, SamplingParams
    cases = json.loads(cases_path.read_text())
    config = json.loads(config_path.read_text())['speculative_config']
    engine = LLM(model='/model-cache/base', dtype='bfloat16', max_model_len=22528,
                 max_num_seqs=48, max_num_batched_tokens=22528, gpu_memory_utilization=.6,
                 enable_prefix_caching=False, enable_chunked_prefill=True, seed=2671+cases[0]['group'],
                 logprobs_mode='processed_logprobs', limit_mm_per_prompt={'image':0,'video':0},
                 compilation_config={'cudagraph_mode':'FULL_AND_PIECEWISE'}, disable_log_stats=False,
                 speculative_config=config)
    def generate(prompts,n):
        return engine.generate([{'prompt_token_ids':p} for p in prompts],
                               SamplingParams(temperature=1., top_p=1., max_tokens=n, ignore_eos=True,
                                              logprobs=0, detokenize=False), use_tqdm=False)
    def counts():
        return {m.name:m.value for m in engine.get_metrics()
                if 'spec_decode' in m.name and isinstance(getattr(m,'value',None),(int,float))}
    try:
        generate(cases[0]['prompts'][:2],32)
        with out.open('x') as stream:
            for case in cases:
                base = counts()
                start = time.monotonic()
                results = generate(case['prompts'],case['count'])
                wall = time.monotonic()-start
                ms = [r.metrics for r in results]
                assert len(results)==case['batch'] and all(len(r.outputs[0].token_ids)==case['count'] for r in results)
                stats = {k:v-base.get(k,0) for k,v in counts().items()}
                blocks = stats.get('vllm:spec_decode_num_drafts',0)
                accepted = stats.get('vllm:spec_decode_num_accepted_tokens',0)
                entry = {k:v for k,v in case.items() if k!='prompts'}
                entry.update(seconds=wall, after_prefill=max(m.last_token_ts for m in ms)-max(m.first_token_ts for m in ms),
                             blocks=blocks, emitted_per_block=(1+accepted/blocks) if blocks else None)
                stream.write(json.dumps(entry)+'\n');stream.flush()
                del results;gc.collect()
    finally:
        engine.llm_engine.engine_core.shutdown()


def report(before, after, out):
    def load(root):
        rows=[json.loads(line) for file in sorted(root.glob('*.jsonl')) for line in file.read_text().splitlines()]
        return {(r['group'],r['repeat'],r['batch']):r for r in rows}
    x,y = load(before),load(after)
    assert x.keys()==y.keys() and len(x)==40
    output={}
    for batch in (48,28,12,4,1,None):
        idx=[i for i in x if batch is None or i[-1]==batch]
        assert all(x[i]['count']==y[i]['count'] and x[i]['context']==y[i]['context'] for i in idx)
        ratios={k:math.exp(fmean(math.log(x[i][k]/y[i][k]) for i in idx)) for k in ('seconds','after_prefill')}
        span=[fmean(v[i]['emitted_per_block'] for i in idx) for v in (x,y)] if all(
            v[i]['emitted_per_block'] is not None for v in (x,y) for i in idx) else None
        output[str(batch) if batch else 'all']=dict(paired_cases=len(idx), ratios=ratios, mean_spans=span)
    out.write_text(json.dumps(output,indent=2)+'\n')
    print(out.read_text(),flush=True)


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);sub=cli.add_subparsers(dest='op',required=True)
    for name,keys in [('make',('build','out')),('run',('cases','config','out')),('report',('before','after','out'))]:
        cmd=sub.add_parser(name)
        for k in keys:cmd.add_argument(k,type=Path)
        if name=='make':cmd.add_argument('--fold',type=int,choices=range(53),default=0,
                                         help='source row mod 53; 0 is held out, other folds are for tuning')
    args=cli.parse_args()
    if args.op=='make':make(args.build,args.out,args.fold)
    elif args.op=='run':run(args.cases,args.config,args.out)
    else:report(args.before,args.after,args.out)
