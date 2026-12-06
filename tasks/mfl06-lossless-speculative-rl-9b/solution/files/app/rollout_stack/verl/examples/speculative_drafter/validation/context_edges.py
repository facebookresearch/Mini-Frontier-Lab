"""Replay ordinary policy samples at mixed prefill and context-length boundaries."""
import json
import random

import numpy as np

from worker_prompts import test_prefixes


def cases():
    rng = random.Random(73041)
    blocks = test_prefixes()
    # Interleave new, long and clipped rows. Several prefills cannot fit in
    # one scheduler iteration. The last few positions may not fit a full draft.
    lengths = [22527, 31, 18433, 22522, 2047, 4097, 22519, 1, 11183, 22481, 197, 769]
    rows = []
    for j, n in enumerate(lengths):
        seq = []
        while len(seq) < n:
            chunk = rng.choice(blocks)
            lo = rng.randrange(len(chunk) - 64)
            seq.extend(chunk[lo:lo+rng.randrange(3, 64)])
        rows.append((seq[:n], min(22528 - n, 92 + (j * 23) % 102)))
    return rows


def check(engine, directory, replay):
    from vllm import SamplingParams
    rows = cases()
    prompts = [{'prompt_token_ids': ids} for ids, _ in rows]
    kwargs = dict(ignore_eos=True, detokenize=False, logprobs=0)
    path = directory / 'context_edges.json'
    if not replay:
        params = [SamplingParams(temperature=1., max_tokens=n, **kwargs) for _, n in rows]
    else:
        saved = json.loads(path.read_text())
        params = [SamplingParams(temperature=0., max_tokens=n, extra_args={'replay': rec['ids']}, **kwargs)
                  for (_, n), rec in zip(rows, saved, strict=True)]
    results = engine.generate(prompts, params, use_tqdm=False)
    drawn = []
    for (prompt, count), result in zip(rows, results, strict=True):
        seq = result.outputs[0]
        assert len(seq.token_ids) == len(seq.logprobs) == count
        drawn.append(dict(context=len(prompt), ids=list(seq.token_ids),
                          logp=[ls[t].logprob for t, ls in zip(seq.token_ids, seq.logprobs)]))
    if not replay:
        path.write_text(json.dumps(drawn))
        return
    differences = []
    for sample, teacher in zip(saved, drawn, strict=True):
        assert sample['ids'] == teacher['ids'] and sample['context'] == teacher['context']
        differences.append(np.asarray(teacher['logp']) - sample['logp'])
    def statistics(x):
        return dict(tokens=len(x), signed=float(x.mean()), mae=float(abs(x).mean()),
                    abs_p99=float(np.quantile(abs(x), .99)))
    all_scores = np.concatenate(differences)
    longs = np.concatenate([x for x, r in zip(differences, drawn) if r['context'] >= 10000])
    summary = dict(contexts=[r['context'] for r in drawn], all=statistics(all_scores), long=statistics(longs))
    (directory / 'context_replay.json').write_text(json.dumps(summary, indent=2))
    print('CONTEXT_EDGES', json.dumps(summary), flush=True)
    # Independent BF16 batch shapes may change rounding. These are gross
    # alignment/state-error checks, separate from logit-array equality tests.
    for field in ('long', 'all'):
        assert summary[field]['mae'] < .09 and abs(summary[field]['signed']) < .04, summary
