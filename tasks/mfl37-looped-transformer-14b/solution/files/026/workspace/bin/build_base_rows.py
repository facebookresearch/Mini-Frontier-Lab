#!/usr/bin/env python3
"""Rehearsal rows from base-model samples; only the generated continuation is supervised.
Held-out (never trained): mcq>=4800, txt>=3100, mth>=3100, bdocS>=2400."""
import json, random, re, collections
EOT = 151643
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
def distinct4(ids):
    n = len(ids)
    if n < 8: return 0
    g = [tuple(ids[i:i+4]) for i in range(n-3)]
    return len(set(g)) / len(g)
def held(key):
    m = re.match(r'([a-zA-Z]+?)(\d+)$', key); k, i = m.group(1), int(m.group(2))
    return (k == 'mcq' and i >= 4800) or (k == 'txt' and i >= 3100) or (k == 'mth' and i >= 3100) or (k == 'bdocS' and i >= 2400)
rows, hold, stats = [], [], collections.Counter()
for line in open('/workspace/gen/base/raw.jsonl'):
    r = json.loads(line)
    if 'error' in r: stats['error'] += 1; continue
    gen = list(r['token_ids'])
    while gen and gen[-1] in (151643, 151645): gen = gen[:-1]
    if any(t >= 151643 for t in gen): stats['special'] += 1; continue
    if len(gen) < 150: stats['short'] += 1; continue
    if distinct4(gen) < 0.6: stats['repetitive'] += 1; continue
    p = [EOT] if r['kind'] == 'bdoc' else tok.encode(r['prompt_text'], add_special_tokens=False)
    row = {'id': 'base:' + r['key'], 'kind': r['kind'], 'ids': p + gen, 'completion_start': len(p)}
    (hold if held(r['key']) else rows).append(row); stats['kept_' + r['kind']] += 1
random.Random(11).shuffle(rows)
with open('/workspace/gen/base/rows_all.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r) + '\n')
with open('/workspace/gen/base/heldout.jsonl', 'w') as f:
    for r in hold: f.write(json.dumps(r) + '\n')
print(dict(stats)); print('train rows', len(rows), 'tokens', sum(len(r['ids']) for r in rows), 'heldout', len(hold))
by = collections.defaultdict(list)
for r in rows: by[r['kind']].append(r)
parts = {'A': [], 'B': [], 'C': []}
for k, v in by.items():
    for i, r in enumerate(v): parts['ABC'[i % 3]].append(r)
for name, v in parts.items():
    random.Random(5).shuffle(v)
    with open(f'/workspace/gen/base/rows_{name}.jsonl', 'w') as f:
        for r in v: f.write(json.dumps(r) + '\n')
    print(name, len(v), sum(len(r['ids']) for r in v), collections.Counter(r['kind'] for r in v))
