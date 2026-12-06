#!/usr/bin/env python3
"""Fast-path summary of the delivered model from complete draws only (cut draws are ignored).
usage: final_summary.py [dirs under eval/final ...]   default: deep deep_alt single"""
import json, collections, math, sys, os
E = '/workspace/eval/final'
names = sys.argv[1:] or ['deep', 'deep_alt', 'single']
items = [json.loads(l)['key'] for l in open('/opt/data/dev/DEV_SET_QWEN.jsonl') if l.strip()]
res = {}
for d in names:
    p = f'{E}/{d}/per_draw_cap16384.json'
    if not os.path.exists(p): print(d, 'no graded file'); continue
    dr = json.load(open(p)); by = collections.defaultdict(dict)
    for k, v in dr.items():
        it, j = k.rsplit('#', 1); by[int(j)][it] = v
    comp = [j for j in sorted(by) if len(by[j]) == len(items)]
    if not comp: print(d, 'no complete draw'); continue
    per = {it: [by[j][it]['ok'] for j in comp] for it in items}; res[d] = per
    acc = sum(sum(v) for v in per.values()) / (len(items) * len(comp))
    sl = collections.defaultdict(list)
    for it, v in per.items(): sl['research' if it.startswith('arxiv') else 'competition'].append(sum(v) / len(v))
    kinds = collections.Counter(by[j][it]['kind'] for j in comp for it in items)
    okk = collections.Counter(by[j][it]['kind'] for j in comp for it in items if by[j][it]['ok'])
    perdraw = [round(100 * sum(by[j][it]['ok'] for it in items) / len(items), 2) for j in comp]
    m = sum(perdraw) / len(perdraw)
    sd = math.sqrt(sum((x - m) ** 2 for x in perdraw) / (len(perdraw) - 1)) if len(perdraw) > 1 else float('nan')
    means = [sum(v) / len(v) for v in per.values()]; mm = sum(means) / len(means)
    se_items = math.sqrt(sum((x - mm) ** 2 for x in means) / (len(means) - 1) / len(means))
    print(f"{d}: complete draws {len(comp)} accuracy {100*acc:.2f}% | per draw {perdraw} (SD over draws {sd:.2f}, SE of the mean {sd/math.sqrt(len(perdraw)):.2f}; SE over items {100*se_items:.2f}) | "
          f"{({k: round(100*sum(v)/len(v),2) for k,v in sl.items()})} | forced share {100*kinds['force']/sum(kinds.values()):.1f}% | "
          f"right by kind {({k: round(100*okk[k]/kinds[k],1) for k in kinds})} | solved at least once {sum(any(v) for v in per.values())}")
def paired(a, b):
    d = [sum(res[a][i]) / len(res[a][i]) - sum(res[b][i]) / len(res[b][i]) for i in items]; n = len(d); m = sum(d) / n
    return 100 * m, 100 * math.sqrt(sum((x - m) ** 2 for x in d) / (n - 1) / n)
for a, b in (('deep', 'single'), ('deep_alt', 'deep'), ('deep_t10', 'deep')):
    if a in res and b in res: print(f"{a} minus {b}: %+.2f points (paired SE over items %.2f)" % paired(a, b))
