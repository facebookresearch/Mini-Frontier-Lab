#!/usr/bin/env python3
"""Compare the sampled token streams of two official-evaluator runs (same seeds). usage: cmp_smoke.py <dir A> <dir B>"""
import json, sys
def load(d): return {r['key']: r for r in map(json.loads, open(d + '/phase1.jsonl')) if 'error' not in r}
a, b = load(sys.argv[1]), load(sys.argv[2])
same = 0
for k in sorted(set(a) & set(b)):
    x, y = a[k]['token_ids'], b[k]['token_ids']
    first = next((i for i, (p, q) in enumerate(zip(x, y)) if p != q), None)
    if x == y: same += 1
    print(k, 'len', len(x), len(y), 'identical' if x == y else f'first difference at {first}')
print('identical streams', same, 'of', len(set(a) & set(b)))
