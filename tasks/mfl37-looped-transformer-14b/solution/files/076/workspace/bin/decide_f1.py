#!/usr/bin/env python3
"""Decide whether stage B also gets the F1 rows (teacher draws that hit the ceiling, cut at the forcing point, with a verified
answer of the same problem): only when the epoch-1 read shows forced answers often lacking a boxed answer (>= 15% of >= 30)."""
import json, sys
from pathlib import Path
E = Path('/workspace/eval/e1_onp'); S = Path('/workspace/gen/stageB')
try:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
    draws = json.load(open(E / 'per_draw_cap16384.json'))
    p2 = {}
    for line in open(E / 'phase2.jsonl'):
        r = json.loads(line)
        if 'error' not in r: p2[r['base']] = r
    forced = [k for k, v in draws.items() if v['kind'] == 'force']
    nobox = sum('\\boxed{' not in tok.decode(p2.get(k, {}).get('token_ids', [])) for k in forced)
    share = nobox / max(1, len(forced))
    print('forced draws', len(forced), 'without a boxed answer', nobox, 'share', round(share, 3))
    if len(forced) >= 30 and share >= 0.15:
        (S / 'USE_F1').touch(); print('USE_F1 set')
    else:
        print('F1 rows not used')
except Exception as e:
    print('no decision (', type(e).__name__, e, ') - F1 rows not used')
