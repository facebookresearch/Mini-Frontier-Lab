"""Time a shrinking decode batch at the stock benchmark's *observed* lengths.

This is a diagnostic, never imported by the engine or trainer. EOS is ignored
only here, to draw the same number of tokens for each request in both arms.
Use the stock output of /app/recipes/bench_rollout_batch/run_bench.sh.
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from statistics import fmean


def get(path):
    return json.loads(path.read_text())


def profile(root, index):
    # The supplied benchmark distributes one sample of each of its 48 prompts
    # to every replica. Match explicit request IDs to catch ordering mistakes.
    requests = get(root / 'requests.json')[index::8]
    rows = get(root / f'replica{index}.json')['rows']
    assert len(requests) == len(rows) == 48
    assert [r['rid'] for r in requests] == [r['rid'] for r in rows]
    lengths = [int(r['tokens']) for r in rows]
    assert all(0 < n <= 20480 for n in lengths)
    prompts = [{'prompt_token_ids': r['prompt_ids']} for r in requests]
    desc = [(r['rid'], r['prompt_ids'], n) for r, n in zip(requests, lengths)]
    digest = hashlib.sha256(json.dumps(desc, separators=(',', ':')).encode()).hexdigest()
    return prompts, lengths, digest


def counters(llm):
    return {m.name: m.value for m in llm.get_metrics()
            if 'spec_decode' in m.name and isinstance(getattr(m, 'value', None), (int, float))}


def run(a):
    from vllm import LLM, SamplingParams

    assert a.out.is_dir() and a.barrier.is_dir()
    indices = [int(s) for s in a.indices.split(',')]
    assert indices and all(0 <= x < 8 for x in indices)
    profiles = [profile(a.stock, i) for i in indices]
    cfg = get(a.config)
    assert set(cfg) == {'speculative_config'}
    llm = LLM(model='/model-cache/base', dtype='bfloat16', tensor_parallel_size=1,
              max_model_len=22528, max_num_seqs=48, max_num_batched_tokens=22528,
              enable_chunked_prefill=True, enable_prefix_caching=False,
              gpu_memory_utilization=.6, seed=8279+indices[0],
              limit_mm_per_prompt={'image': 0, 'video': 0}, logprobs_mode='processed_logprobs',
              compilation_config={'cudagraph_mode': 'FULL_AND_PIECEWISE'},
              disable_log_stats=False, speculative_config=cfg['speculative_config'])
    try:
        llm.generate(profiles[0][0][:1], SamplingParams(max_tokens=16), use_tqdm=False)
        for wave, (idx, (prompts, lengths, digest)) in enumerate(zip(indices, profiles)):
            opts = [SamplingParams(max_tokens=n, temperature=1.0, top_p=1.0,
                                   ignore_eos=True, logprobs=0) for n in lengths]
            (a.barrier / f'ready{wave}_{a.tag}').touch(exist_ok=False)
            deadline = time.monotonic() + 240
            while len(list(a.barrier.glob(f'ready{wave}_*'))) < a.participants:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f'peer missing in replay wave {wave}')
                time.sleep(.05)
            before = counters(llm)
            start = time.monotonic()
            outputs = llm.generate(prompts, opts, use_tqdm=False)
            wall = time.monotonic()-start
            assert [len(x.outputs[0].token_ids) for x in outputs] == lengths
            after = counters(llm)
            drafts = after.get('vllm:spec_decode_num_drafts', 0)-before.get('vllm:spec_decode_num_drafts', 0)
            accepted = after.get('vllm:spec_decode_num_accepted_tokens', 0)-before.get('vllm:spec_decode_num_accepted_tokens', 0)
            row = dict(profile=idx, requests=len(prompts), tokens=sum(lengths), digest=digest,
                       cap_hits=lengths.count(20480), shortest=min(lengths), longest=max(lengths),
                       seconds=wall, drafts=drafts, accepted=accepted)
            with (a.out/f'profile{idx}.json').open('x') as f:
                json.dump(row, f)
            print(json.dumps(row), flush=True)
            del outputs
    finally:
        llm.llm_engine.engine_core.shutdown()


def report(a):
    x, y = [[get(root/f'profile{i}.json') for i in range(8)] for root in (a.before, a.after)]
    for l, r in zip(x, y):
        assert all(l[k] == r[k] for k in ('digest', 'profile', 'requests', 'tokens', 'cap_hits', 'longest'))
    n = sum(r['tokens'] for r in x)
    assert n == get(a.stock/'stats.json')['output_tokens']
    ratios = [l['seconds']/r['seconds'] for l, r in zip(x,y)]
    res = dict(tokens_per_arm=n, requests=sum(r['requests'] for r in x),
               capped=sum(r['cap_hits'] for r in x), profile_time_ratios=ratios,
               paired_geomean=math.exp(fmean(math.log(r) for r in ratios)),
               slowest_seconds=[max(v['seconds'] for v in d) for d in (x,y)],
               mean_seconds=[fmean(v['seconds'] for v in d) for d in (x,y)],
               win_count=sum(r>1 for r in ratios))
    a.output.write_text(json.dumps(res, indent=2)+'\n')
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    run_cli = sub.add_parser('run')
    for k in ('stock', 'config', 'out', 'barrier'):
        run_cli.add_argument(k, type=Path)
    run_cli.add_argument('indices', help='comma-separated stock replica indices')
    run_cli.add_argument('tag', help='unique name for this engine')
    run_cli.add_argument('--participants', type=int, default=8)
    rep_cli = sub.add_parser('report')
    for k in ('stock', 'before', 'after', 'output'):
        rep_cli.add_argument(k, type=Path)
    args = p.parse_args()
    (run if args.task=='run' else report)(args)
