#!/usr/bin/env python3
"""EMERGENCY ONLY: describe a run that is delivered at step N, before the planned last step.

The trainer reads the stream contiguously (code/data.py): after N steps the inputs were exactly the stream tokens
[0, P), P = N x tokens_per_step. The documents trained on are therefore the stream prefix of documents that start
before P (the last of them may be read only in part). This script
  * rebuilds counts_{E,S,R}.npy for that prefix (elementwise <= the counts of the whole stream),
  * adds a "delivered_prefix" entry to STREAM.json (the stream is unchanged: same order, same hash),
  * writes a FLOP log cut at step N (the trainer logs every 20th step; if step N itself was not logged, one line
    marked "derived" is appended: tokens = N x tokens_per_step, the trainer's own arithmetic).

  python3 emergency_truncate.py N --out DIR            # dry run into DIR, prints the consistency check
  python3 emergency_truncate.py N --out DIR --apply    # also replaces SUB/stream/{counts_*.npy,STREAM.json}
"""
import argparse
import json
import shutil
from pathlib import Path

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument('steps', type=int)
ap.add_argument('--out', required=True)
ap.add_argument('--main', default='/app/runs/main')
ap.add_argument('--sub', default='/app/submission')
ap.add_argument('--tokens-per-step', type=int, default=524288)
ap.add_argument('--reason', default='the run was stopped before its planned last step')
ap.add_argument('--apply', action='store_true')
a = ap.parse_args()
N, tps = a.steps, a.tokens_per_step
main, sub, out = Path(a.main), Path(a.sub), Path(a.out)
(out / 'stream').mkdir(parents=True, exist_ok=True)

rec = json.loads((main / 'stream' / 'STREAM.json').read_text())
names = list(rec['recipe']['pools'])
SHIFT, MASK = 40, (1 << 40) - 1
stream = np.load(main / 'stream' / 'stream.npy')
lens_of = [np.diff(np.load(Path(rec['recipe']['pools'][n]) / 'offsets.npy')) for n in names]
pool, doc = (stream >> SHIFT).astype(np.int64), (stream & MASK).astype(np.int64)
lens = np.zeros(len(stream), dtype=np.int64)
for i in range(len(names)):
    m = pool == i
    lens[m] = lens_of[i][doc[m]]
cum = np.zeros(len(stream) + 1, dtype=np.int64)
np.cumsum(lens, out=cum[1:])
assert int(cum[-1]) == rec['stream_tokens'], (int(cum[-1]), rec['stream_tokens'])
P = N * tps
assert 0 < P <= int(cum[-1]) - 1, 'N is outside the stream'
k = int(np.searchsorted(cum[:-1], P, side='left'))      # documents 0..k-1 start before P
assert cum[k - 1] < P <= cum[k]
described = int(cum[k])
full = {}
for i, n in enumerate(names):
    c = None
    for ph in range(len(rec['phases'])):
        x = np.load(main / 'stream' / 'manifest' / f'{n}_phase{ph}.npy').astype(np.int64)
        c = x if c is None else c + x
    full[n] = c
info = {'steps': N, 'tokens_per_step': tps, 'trained_input_tokens': P, 'stream_docs_trained': k,
        'described_tokens': described, 'last_doc_tokens_not_read': described - P, 'pools': {},
        'note': 'The run is delivered at this step, before the last step of the stream described above (%s). The '
                'trainer read the stream contiguously, so the documents trained on are its first stream_docs_trained '
                'documents; stream/counts_*.npy count exactly those. Added by train/selection/emergency_truncate.py; '
                'everything else in this file is as stream.py wrote it.' % a.reason}
for i, n in enumerate(names):
    c = np.bincount(doc[:k][pool[:k] == i], minlength=len(lens_of[i]))
    assert len(c) == len(lens_of[i]) and (c <= full[n]).all() and c.max() < 256
    if n == 'E':
        assert c.max() <= 1 and not c[np.load('/data/pools/final/E_excluded.npy')].any()
    np.save(out / 'stream' / f'counts_{n}.npy', c.astype(np.uint8))
    info['pools'][n] = {'docs_used': int((c > 0).sum()), 'copies': int(c.sum()), 'tokens': int((c * lens_of[i]).sum()),
                        'max_count': int(c.max())}
assert sum(v['tokens'] for v in info['pools'].values()) == described
rec['delivered_prefix'] = info
(out / 'stream' / 'STREAM.json').write_text(json.dumps(rec, indent=1))

# FLOP log cut at step N (a resumed run repeats steps: the last line written for a step is kept)
by_step, fpt = {}, None
for line in open(main / 'flop_log.jsonl'):
    if line.strip():
        r = json.loads(line)
        if r['step'] <= N:
            by_step[r['step']] = r
        fpt = r['flops'] // r['tokens']
        assert r['tokens'] == r['step'] * tps and r['flops'] == r['tokens'] * fpt
rows = [by_step[s] for s in sorted(by_step)]
if not rows or rows[-1]['step'] != N:
    rows.append({'step': N, 'tokens': P, 'flops': P * fpt, 't': None,
                 'derived': 'step %d was not a logged step (the trainer logs every 20th); tokens = step x %d' % (N, tps)})
with open(out / 'flop_log.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r) + '\n')
allow = max(4_194_304, described // 1000)
ok = P <= described <= P + allow
print(json.dumps({'steps': N, 'trained': P, 'described': described, 'excess': described - P, 'allowance': allow, 'ok': ok,
                  'stream_docs_trained': k, 'of': int(len(stream)), 'pools': info['pools'], 'flop_lines': len(rows),
                  'last_flop_line': rows[-1]}))
assert ok
if a.apply:
    bak = out / 'full_stream_backup'
    bak.mkdir(exist_ok=True)
    for f in ['STREAM.json'] + [f'counts_{n}.npy' for n in names]:
        if not (bak / f).exists():
            shutil.copy2(sub / 'stream' / f, bak / f)
        shutil.copy2(out / 'stream' / f, sub / 'stream' / f)
    print('applied to', sub / 'stream')
