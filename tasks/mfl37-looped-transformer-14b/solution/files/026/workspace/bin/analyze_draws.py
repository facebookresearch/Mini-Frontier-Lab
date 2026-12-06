#!/usr/bin/env python3
"""Per-draw analysis of a fast_eval output dir: finish kind, length, correctness, repetition in the tail of the thinking.
usage: analyze_draws.py <eval dir> [cap=16384]"""
import json, sys, collections, statistics as st
from pathlib import Path
d = Path(sys.argv[1]); cap = sys.argv[2] if len(sys.argv) > 2 else '16384'
draws = json.load(open(d / f'per_draw_cap{cap}.json'))
p1 = {}
for line in open(d / 'phase1.jsonl'):
    r = json.loads(line)
    if 'error' not in r: p1[r['key']] = r
def rep(ids, w=2000):
    t = ids[-w:]
    g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return len(set(g)) / max(1, len(g))
by = collections.defaultdict(list)
for k, v in draws.items():
    r = p1.get(k)
    if r is None: continue
    ids = r['token_ids']
    think_end = ids.index(151668) if 151668 in ids else None
    by[v['kind']].append({'key': k, 'n': v['n'], 'ok': v['ok'], 'raw_n': len(ids), 'think_end': think_end,
                          'rep_tail': rep(ids[:15360] if think_end is None else ids[:think_end]), 'item': r.get('item')})
tot = sum(len(v) for v in by.values())
for kind, v in sorted(by.items()):
    ns = sorted(x['n'] for x in v); reps = [x['rep_tail'] for x in v]
    print(f"{kind}: draws {len(v)} ({len(v)/tot:.3f}) acc {sum(x['ok'] for x in v)/len(v):.3f} tokens median {ns[len(ns)//2]} p90 {ns[int(len(ns)*.9)]} "
          f"tail distinct-4gram median {st.median(reps):.2f} share<0.3 {sum(x<0.3 for x in reps)/len(reps):.2f} share<0.5 {sum(x<0.5 for x in reps)/len(reps):.2f}")
same = by.get('same', [])
for lo, hi in ((0, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 99999)):
    s = [x for x in same if lo <= x['n'] < hi]
    if s: print(f"  natural finish, {lo}-{hi} tokens: {len(s)} draws, acc {sum(x['ok'] for x in s)/len(s):.3f}")
f = by.get('force', [])
for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01)):
    s = [x for x in f if lo <= x['rep_tail'] < hi]
    if s: print(f"  forced, tail distinct ratio {lo}-{hi}: {len(s)} draws, acc {sum(x['ok'] for x in s)/len(s):.3f}")
json.dump(by, open(d / 'draw_analysis.json', 'w'))
