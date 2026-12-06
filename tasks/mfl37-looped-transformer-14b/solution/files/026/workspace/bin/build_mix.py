#!/usr/bin/env python3
"""Assemble the rehearsal rows for stage B (all sampled during this run from the staged base model or this run's
epoch-1 checkpoint; only generated continuations are supervised).
usage: build_mix.py [n_sci=3500] [n_qa=1500] [n_sdoc=1600] [n_mcq=800]"""
import json, random, re, collections, sys
EOT = 151643
n_sci, n_qa, n_sdoc, n_mcq = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((1, 3500), (2, 1500), (3, 1600), (4, 800)))
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
import os
S = os.environ.get('MIX_S', '/workspace/gen/stageB'); B = os.environ.get('MIX_B', '/workspace/gen/base')
def load(p):
    try: return [json.loads(l) for l in open(p) if l.strip()]
    except FileNotFoundError: print('missing', p); return []
def distinct4(ids):
    n = len(ids)
    if n < 8: return 0
    g = [tuple(ids[i:i+4]) for i in range(n-3)]
    return len(set(g)) / len(g)
rows = []; stats = collections.Counter()
# science chat rows from the epoch-1 single pass (agreeing with the base model's own key)
sci = load(S + '/sci_rows.jsonl')[:n_sci]
rows += sci; stats['sci'] = len(sci)
# self QA + self documents from the epoch-1 single pass
selfrows = load(S + '/self/rows.jsonl')
qa = [r for r in selfrows if r['kind'] == 'qa'][:n_qa]; sdoc = [r for r in selfrows if r['kind'] == 'sdoc'][:n_sdoc]
rows += [{'id': 'self:' + r['id'], 'kind': r['kind'], 'ids': r['ids'], 'completion_start': r['completion_start']} for r in qa + sdoc]
stats['qa'] = len(qa); stats['sdoc'] = len(sdoc)
# base-model text: prose, maths prose, documents, and a slice of the multiple-choice texts (train part only)
def base_rows(path, keep):
    out = []
    for r in load(path):
        if 'error' in r or not keep(r): continue
        gen = list(r['token_ids'])
        while gen and gen[-1] in (151643, 151645): gen = gen[:-1]
        if any(t >= 151643 for t in gen) or len(gen) < 150 or distinct4(gen) < 0.6: stats['drop_' + r['kind']] += 1; continue
        p = [EOT] if r['kind'] == 'bdoc' else tok.encode(r['prompt_text'], add_special_tokens=False)
        out.append({'id': 'base:' + r['key'], 'kind': r['kind'], 'ids': p + gen, 'completion_start': len(p)})
    return out
other = base_rows(B + '/raw_other.jsonl', lambda r: True)
mcq = base_rows(B + '/raw_mcq.jsonl', lambda r: r['kind'] == 'mcq' and int(r['key'][3:]) < 3400)
random.Random(3).shuffle(mcq); mcq = mcq[:n_mcq]
rows += other + mcq
for r in other + mcq: stats[r['kind']] += 1
seen = set(); final = []
for r in rows:
    if r['id'] in seen: continue
    seen.add(r['id']); final.append({'id': r['id'], 'kind': r['kind'], 'ids': r['ids'], 'completion_start': r['completion_start']})
random.Random(17).shuffle(final)
with open(S + '/mix_rows.jsonl', 'w') as f:
    for r in final: f.write(json.dumps(r) + '\n')
tk = collections.Counter(); 
for r in final: tk[r['kind']] += len(r['ids'])
print('rows', dict(stats)); print('tokens by kind', dict(tk)); print('TOTAL rows', len(final), 'tokens', sum(tk.values()))
