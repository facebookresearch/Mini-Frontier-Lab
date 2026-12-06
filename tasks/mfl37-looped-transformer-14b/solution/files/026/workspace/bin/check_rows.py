#!/usr/bin/env python3
"""Validate self-rows files for the trainer and print totals. usage: check_rows.py file1,file2,..."""
import json, sys, collections
V = 151936; CTX = 16384
tot = collections.Counter(); ids_seen = set(); bad = 0
for path in sys.argv[1].split(','):
    c = collections.Counter()
    for line in open(path):
        if not line.strip(): continue
        r = json.loads(line); ids = r['ids']; s = r['completion_start']
        ok = isinstance(s, int) and 1 <= s < len(ids) <= CTX and all(isinstance(t, int) and 0 <= t < V for t in ids)
        if not ok or r['id'] in ids_seen: bad += 1; print('BAD', path, r['id'], len(ids), s); continue
        ids_seen.add(r['id'])
        c['rows'] += 1; c['tokens'] += len(ids); c['supervised'] += len(ids) - s
    print(path, dict(c)); tot.update(c)
print('TOTAL', dict(tot), 'bad', bad)
