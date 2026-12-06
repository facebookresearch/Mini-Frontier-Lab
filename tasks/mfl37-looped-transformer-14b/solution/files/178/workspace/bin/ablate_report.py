#!/usr/bin/env python3
"""Paired comparison of two fast_eval output dirs made with the same items (base arm first, alt arm second).
Only complete draws are used (draw k counts when every item has a graded draw k), so a cut run stays unbiased.
Prints accuracy per arm, the paired difference with three error estimates, finish kinds, length and loop statistics.
usage: ablate_report.py <base dir> <alt dir> [cap=16384] [set=/opt/data/dev/DEV_SET_QWEN.jsonl]"""
import json, sys, math, collections, random
cap = sys.argv[3] if len(sys.argv) > 3 else '16384'
SET = sys.argv[4] if len(sys.argv) > 4 else '/opt/data/dev/DEV_SET_QWEN.jsonl'
items = [json.loads(l) for l in open(SET) if l.strip()]
keys = [r['key'] for r in items]; sl = {r['key']: r.get('set', '?') for r in items}
def rep(ids, w=2000):
    t = ids[-w:]; g = [tuple(t[i:i + 4]) for i in range(len(t) - 3)]
    return len(set(g)) / max(1, len(g))
def load(d):
    draws = json.load(open(f'{d}/per_draw_cap{cap}.json'))
    p1 = {}
    for line in open(f'{d}/phase1.jsonl'):
        try: r = json.loads(line)
        except Exception: continue
        if 'error' not in r: p1[r['key']] = r
    byk = collections.defaultdict(dict)
    for k, v in draws.items():
        it, dk = k.rsplit('#', 1)
        if k in p1: byk[int(dk)][it] = (k, v)
    complete = sorted(k for k, v in byk.items() if all(i in v for i in keys))
    rows = []
    for k in complete:
        for it in keys:
            key, v = byk[k][it]; ids = p1[key]['token_ids']
            te = ids.index(151668) if 151668 in ids else None
            think = ids[:15360] if te is None else ids[:te]
            rows.append({'item': it, 'draw': k, 'ok': bool(v['ok']), 'kind': v['kind'], 'n': v['n'], 'raw_n': len(ids),
                         'think_n': len(think), 'rep': rep(think) if len(think) >= 400 else 1.0})
    return complete, rows
def summarize(name, complete, rows):
    per = collections.defaultdict(list)
    for r in rows: per[r['item']].append(r['ok'])
    acc = sum(sum(v) / len(v) for v in per.values()) / len(per)
    out = {'draws': len(complete), 'accuracy': acc}
    for s in sorted(set(sl.values())):
        ks = [k for k in keys if sl[k] == s]
        out['acc_' + s] = sum(sum(per[k]) / len(per[k]) for k in ks) / len(ks)
    n = len(rows); kinds = collections.Counter(r['kind'] for r in rows)
    out['share'] = {k: round(v / n, 4) for k, v in sorted(kinds.items())}
    out['acc_by_kind'] = {k: round(sum(r['ok'] for r in rows if r['kind'] == k) / max(1, kinds[k]), 4) for k in sorted(kinds)}
    loop = [r for r in rows if r['rep'] < 0.3]
    out['loop_share_all'] = round(len(loop) / n, 4)
    f = [r for r in rows if r['kind'] == 'force']
    out['loop_share_of_forced'] = round(sum(r['rep'] < 0.3 for r in f) / max(1, len(f)), 4)
    out['acc_forced_loop'] = round(sum(r['ok'] for r in f if r['rep'] < 0.3) / max(1, sum(r['rep'] < 0.3 for r in f)), 4)
    out['acc_forced_noloop'] = round(sum(r['ok'] for r in f if r['rep'] >= 0.3) / max(1, sum(r['rep'] >= 0.3 for r in f)), 4)
    ln = sorted(r['n'] for r in rows); out['mean_tokens'] = round(sum(ln) / n); out['median_tokens'] = ln[n // 2]
    nat = sorted(r['n'] for r in rows if r['kind'] == 'same'); out['natural_median_tokens'] = nat[len(nat) // 2] if nat else 0
    out['solved_at_least_once'] = sum(any(v) for v in per.values())
    print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}))
    return per
A = load(sys.argv[1]); B = load(sys.argv[2])
pa = summarize('base', *A); pb = summarize('alt ', *B)
d = [sum(pb[k]) / len(pb[k]) - sum(pa[k]) / len(pa[k]) for k in keys]
n = len(d); m = sum(d) / n
se_items = math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
def v(x):
    k = len(x); p = sum(x) / k
    return p * (1 - p) / max(1, k - 1)
se_samp = math.sqrt(sum(v(pa[k]) + v(pb[k]) for k in keys)) / n
rng = random.Random(1); bs = []
for _ in range(4000):
    t = 0.0
    for k in keys:
        a, b = pa[k], pb[k]
        t += sum(rng.choice(b) for _ in b) / len(b) - sum(rng.choice(a) for _ in a) / len(a)
    bs.append(t / n)
mb = sum(bs) / len(bs); sd_boot = math.sqrt(sum((x - mb) ** 2 for x in bs) / (len(bs) - 1))
print(f"alt minus base: {100*m:+.2f} points | SE over items {100*se_items:.2f} | sampling SE (fixed items) {100*se_samp:.2f} | "
      f"within-problem bootstrap SD {100*sd_boot:.2f} | z(bootstrap) {m/max(sd_boot,1e-9):+.2f} | share of resamples <= 0: {sum(x <= 0 for x in bs)/len(bs):.3f}")
for s in sorted(set(sl.values())):
    ks = [k for k in keys if sl[k] == s]
    ds = [sum(pb[k]) / len(pb[k]) - sum(pa[k]) / len(pa[k]) for k in ks]
    print(f"  {s}: {len(ks)} items, alt minus base {100*sum(ds)/len(ds):+.2f}")
up = sum(x > 0 for x in d); dn = sum(x < 0 for x in d)
print(f"  items better {up}, worse {dn}, equal {n-up-dn}")
