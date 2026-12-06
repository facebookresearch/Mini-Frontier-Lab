#!/usr/bin/env python3
"""Epoch-1 read of pool problems the model has not trained on (fast_eval output): finish kinds, accuracy, forced-answer format,
repetition, lengths vs the teacher's draws of the same problems.  usage: analyze_onp.py <eval dir> [limit=120]"""
import json, sys, collections, pickle, statistics as st
from pathlib import Path
d = Path(sys.argv[1]); limit = int(sys.argv[2]) if len(sys.argv) > 2 else 120
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
import os; items = [json.loads(l) for l in open(os.environ.get('ONP_SET', '/workspace/gen/onp/diag_set.jsonl'))][:limit]
full = {r['key']: r for r in map(json.loads, open('/workspace/gen/onp/set.jsonl'))}
draws = json.load(open(d / 'per_draw_cap16384.json'))
p1 = {}; p2 = {}
for line in open(d / 'phase1.jsonl'):
    r = json.loads(line)
    if 'error' not in r: p1[r['key']] = r
if (d / 'phase2.jsonl').exists():
    for line in open(d / 'phase2.jsonl'):
        r = json.loads(line)
        if 'error' not in r: p2[r['base']] = r
def rep(ids, w=2000):
    t = ids[-w:]; g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return len(set(g)) / max(1, len(g))
rows = []
for k, v in draws.items():
    r = p1[k]; ids = r['token_ids']; it = r['item']
    x = {'key': k, 'item': it, 'tag': it[:2], 'kind': v['kind'], 'ok': v['ok'], 'n': v['n'], 'raw_n': len(ids)}
    if v['kind'] == 'force':
        a = p2.get(k, {}); aid = a.get('token_ids', [])
        txt = tok.decode(aid, skip_special_tokens=False)
        x.update(ans_n=len(aid), ans_fin=a.get('finish_reason'), ans_box='\\boxed{' in txt, ans_think='<think>' in txt or '</think>' in txt,
                 rep_tail=rep(ids[:15360]), ans_text=txt[-300:])
    else:
        te = ids.index(151668) if 151668 in ids else None
        txt = tok.decode(ids[te + 1:] if te is not None else ids[-400:], skip_special_tokens=False)
        x.update(think_n=te, ans_n=(len(ids) - te - 1) if te is not None else None, ans_box='\\boxed{' in txt, rep_tail=rep(ids[:te] if te else ids),
                 n_close=ids.count(151668), n_open=ids.count(151667), ans_text=txt[-300:])
    rows.append(x)
print('draws', len(rows), 'of', len(items), '| errors/missing', len(items) - len(rows))
by = collections.defaultdict(list)
for x in rows: by[x['kind']].append(x)
for kind, v in sorted(by.items()):
    ns = sorted(x['n'] for x in v)
    print(f"{kind}: {len(v)} ({len(v)/len(rows):.3f}) acc {sum(x['ok'] for x in v)/len(v):.3f} tokens median {ns[len(ns)//2]} "
          f"box {sum(x['ans_box'] for x in v)/len(v):.3f} tail-distinct<0.3 {sum(x['rep_tail']<0.3 for x in v)/len(v):.2f} <0.5 {sum(x['rep_tail']<0.5 for x in v)/len(v):.2f}")
print('overall acc', round(sum(x['ok'] for x in rows) / max(1, len(rows)), 4), 'by tag', {t: (round(sum(x['ok'] for x in rows if x['tag'] == t) / max(1, sum(x['tag'] == t for x in rows)), 3), sum(x['tag'] == t for x in rows)) for t in ('U1', 'U2')})
f = by.get('force', [])
if f:
    print('forced answers: finish', collections.Counter(x['ans_fin'] for x in f), 'tokens median', st.median(x['ans_n'] for x in f), 'max', max(x['ans_n'] for x in f),
          'no box', sum(not x['ans_box'] for x in f), 'think tags', sum(x['ans_think'] for x in f))
    for lo, hi in ((0, 0.3), (0.3, 0.5), (0.5, 0.8), (0.8, 1.01)):
        s = [x for x in f if lo <= x['rep_tail'] < hi]
        if s: print(f"  forced, tail distinct ratio {lo}-{hi}: {len(s)} draws, acc {sum(x['ok'] for x in s)/len(s):.3f}, no box {sum(not x['ans_box'] for x in s)}")
    for x in f[:6]: print('   forced sample:', x['key'], x['ok'], x['ans_n'], x['ans_fin'], repr(x['ans_text'][-160:]))
s = by.get('same', [])
for lo, hi in ((0, 2000), (2000, 4000), (4000, 8000), (8000, 12000), (12000, 99999)):
    z = [x for x in s if lo <= x['n'] < hi]
    if z: print(f"  natural finish, {lo}-{hi} tokens: {len(z)} draws, acc {sum(x['ok'] for x in z)/len(z):.3f}")
print('natural: no box', sum(not x['ans_box'] for x in s), 'bad think tags', sum(x['n_close'] != 1 or x['n_open'] != 1 for x in s))
# teacher on the same problems
L = pickle.load(open('/workspace/gen/pool_light.pkl', 'rb'))
pid = {r['key']: full[r['key']]['pid'] for r in items}
tb = collections.defaultdict(list)
for r in L: tb[r['problem_id']].append(r)
tc = collections.Counter(); tl = []
for x in rows:
    for r in tb[pid[x['item']]]:
        fl = r['flags']
        tc['ceil' if fl['ceiling_hit'] else ('nat_ok' if fl['strict_correct'] and fl['natural_finish'] else 'nat_wrong')] += 1
        if fl['strict_correct'] and fl['natural_finish']: tl.append(r['response_tokens'])
n = sum(tc.values())
print('teacher draws of the same problems:', {k: round(v / n, 3) for k, v in tc.items()}, 'ok-draw tokens median', st.median(tl) if tl else None)
sl = [x['n'] for x in s if x['ok']]
print('student natural-correct tokens median', st.median(sl) if sl else None, 'n', len(sl))
json.dump(rows, open(d / 'onp_analysis.json', 'w'))
