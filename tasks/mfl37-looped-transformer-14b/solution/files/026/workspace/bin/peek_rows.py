#!/usr/bin/env python3
"""Print a few decoded rows. usage: peek_rows.py FILE [n=3] [seed=0] [id substring]"""
import json, random, sys
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
rows = [json.loads(l) for l in open(sys.argv[1])]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 3; seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
sub = sys.argv[4] if len(sys.argv) > 4 else ''
rows = [r for r in rows if sub in str(r.get('id') or r.get('key'))]
random.Random(seed).shuffle(rows)
for r in rows[:n]:
    if 'ids' in r:
        s = r['completion_start']; print('=' * 30, r['id'], 'len', len(r['ids']), 'start', s)
        p = tok.decode(r['ids'][:s]); c = tok.decode(r['ids'][s:])
        print(p[-700:]); print('-' * 10 + ' completion'); print(c[:900] + (' [...] ' + c[-500:] if len(c) > 1400 else c[900:]))
    else:
        print('=' * 30, r.get('key'), r.get('fmt'), 'gold', r.get('gold'), 'finish', r.get('finish_reason'), r.get('stop_reason'), 'n', len(r.get('token_ids', [])))
        print((r.get('user') or '')[-500:]); print('-' * 10 + ' completion'); c = r.get('text', ''); print(c[:700] + (' [...] ' + c[-500:] if len(c) > 1200 else c[700:]))
