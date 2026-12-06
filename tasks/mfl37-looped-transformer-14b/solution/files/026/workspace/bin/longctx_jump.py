#!/usr/bin/env python3
"""Classify long-context probe responses: where does the thinking's first quoted record after 'Record 1' land relative to the target?
usage: longctx_jump.py <out.jsonl>..."""
import sys, json, re, collections
sys.path.insert(0, '/workspace/scripts'); import genlib as G
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
for path in sys.argv[1:]:
    c = {t: collections.Counter() for t in ('8k', '13k')}; fin_by = {t: collections.Counter() for t in ('8k', '13k')}
    for line in open(path):
        r = json.loads(line)
        if 'error' in r: continue
        lines = 330 if r['tag'] == '8k' else 560
        target = round(r['pos'] * lines) + 1
        text = tok.decode(G.body(r['token_ids']), skip_special_tokens=False)
        think = text.split('</think>')[0]
        recs = [(int(m.group(1)), m.group(2)) for m in re.finditer(r'Record (\d+)\. The access code for [a-z ]+ is (\d+)', think)]
        recs2 = [x for x in recs if x[0] != 1]
        fin = G.ended_with(r, 151645) and '</think>' in text
        if not recs2: kind = 'no quoted record'
        else:
            first = recs2[0][0]
            kind = 'lands on target' if first == target else ('lands before target' if first < target else 'lands after target')
            if first == target and recs2[0][1] != r['gold']: kind = 'target number, wrong code'
        c[r['tag']][kind] += 1; fin_by[r['tag']][(kind, bool(fin))] += 1
    print(path.split('/')[-1])
    for t in ('8k', '13k'):
        n = sum(c[t].values())
        print('  ', t, 'n', n, {k: v for k, v in sorted(c[t].items())})
        print('      finished by kind', {k[0]: f"{fin_by[t][(k[0], True)]}/{c[t][k[0]]}" for k in sorted(fin_by[t])})
