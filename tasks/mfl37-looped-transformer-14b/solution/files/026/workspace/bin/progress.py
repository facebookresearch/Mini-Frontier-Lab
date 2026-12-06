#!/usr/bin/env python3
"""usage: progress.py <eval dir> <total requests> [mean tokens per request=11400]  -- rows/tokens done and a rough ETA (no text printed)."""
import json, os, sys, time
d, total = sys.argv[1], int(sys.argv[2]); mean = float(sys.argv[3]) if len(sys.argv) > 3 else 11400.0
p = d + '/phase1.jsonl'
rows = [json.loads(l) for l in open(p)] if os.path.exists(p) else []
ok = [r for r in rows if 'error' not in r]
toks = sum(len(r['token_ids']) for r in ok)
t0 = min(os.path.getmtime(os.path.join(d, f)) for f in os.listdir(d) if f.startswith('vllm_')) if any(f.startswith('vllm_') for f in os.listdir(d)) else None
print('rows', len(rows), 'errors', len(rows) - len(ok), 'of', total, 'tokens done', toks, 'time', time.strftime('%H:%M:%S', time.gmtime()))
print('phase2 rows', sum(1 for _ in open(d + '/phase2.jsonl')) if os.path.exists(d + '/phase2.jsonl') else 0, 'GRADE', os.path.exists(d + '/GRADE.json'))
