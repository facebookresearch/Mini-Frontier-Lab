#!/usr/bin/env python3
"""Forced-answer rows from the supplied pool only (train split), in the trainer's self-rows format.
F1: a teacher draw that did not finish (ceiling hit) cut at the grader's forcing point (15,360 generated tokens),
    forcing header appended, target = the final answer of a strict-correct, naturally finished draw of the same problem.
F2: a strict-correct naturally finished draw whose reasoning is longer than 15,360 tokens, cut there, header, its own answer.
Only the answer after the header is supervised."""
import pickle, json, random, sys
from collections import defaultdict, Counter
TE, HEADER, EOS, CUT, CTX = 151668, [198, 151668, 271], 151645, 15360, 16384
rows = pickle.load(open('/workspace/gen/pool_rows.pkl', 'rb'))
rng = random.Random(20261125)
by = defaultdict(list)
for r in rows:
    if r['split'] == 'train': by[r['problem_id']].append(r)
def good(r):
    f = r['flags']
    return bool(f.get('strict_correct') and f.get('natural_finish') and not f.get('source_label_conflict'))
def answer_ids(r):
    ids = r['input_ids']
    if ids.count(TE) != 1: return None
    h = ids.index(TE)
    if ids[h + 1] != 271 or ids[-1] != EOS: return None
    return list(ids[h + 2:])
out = {'F1': [], 'F2': []}; stat = Counter()
for pid, rs in by.items():
    cands = [(r, answer_ids(r)) for r in rs if good(r)]
    cands = [(r, a) for r, a in cands if a is not None and len(a) <= 1021 - 0]
    cands.sort(key=lambda x: len(x[1]))
    for r in rs:
        cs = r['completion_start']; ids = r['input_ids']
        if ids[cs] != 151667: stat['no_think_start'] += 1; continue
        if good(r):
            a = answer_ids(r)
            if a is None: continue
            h = ids.index(TE)
            if h - cs > CUT and cs + CUT + 3 + len(a) <= CTX and len(a) <= 1021:
                new = list(ids[:cs + CUT]) + HEADER + a
                out['F2'].append({'id': 'F2:' + r['row_id'], 'kind': 'F2', 'ids': new, 'completion_start': cs + CUT + 3})
            continue
        if not r['flags'].get('ceiling_hit'): continue
        stat['ceiling'] += 1
        if not cands: stat['ceiling_no_sibling'] += 1; continue
        think = ids[cs:]
        if TE in think[:CUT]: stat['ceiling_closed_early'] += 1; continue
        if len(think) < CUT: stat['ceiling_short'] += 1; continue
        fits = [a for _, a in cands if cs + CUT + 3 + len(a) <= CTX]
        if not fits: stat['ceiling_nofit'] += 1; continue
        a = rng.choice(fits[:max(1, (len(fits) + 1) // 2)])
        new = list(ids[:cs + CUT]) + HEADER + a
        out['F1'].append({'id': 'F1:' + r['row_id'], 'kind': 'F1', 'ids': new, 'completion_start': cs + CUT + 3})
print(dict(stat))
for k, v in out.items():
    print(k, len(v), 'rows', sum(len(x['ids']) for x in v), 'tokens', sum(len(x['ids']) - x['completion_start'] for x in v), 'supervised',
          len({x['id'].split(':')[1].rsplit('#', 1)[0] for x in v}), 'ids')
    with open(f'/workspace/gen/stageB/{k}_rows.jsonl', 'w') as f:
        for x in v: f.write(json.dumps(x) + '\n')
