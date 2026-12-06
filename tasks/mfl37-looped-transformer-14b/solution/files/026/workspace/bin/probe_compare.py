#!/usr/bin/env python3
"""Paired comparison of science-probe outputs (gen_sci_qa.py raw files made with the same items, prompts and seeds).
usage: probe_compare.py A.jsonl B.jsonl [C.jsonl ...]   -- prints per-arm agreement with the base model's own key
(over all items; unfinished / malformed answers count as disagreement) and paired differences against the first arm."""
import json, sys, re, math
sys.path.insert(0, '/workspace/scripts')
import genlib as G
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
ITEMS = {it['qid']: it for it in json.load(open('/workspace/gen/mcq_items.json'))}
def letter(tail):
    b = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', tail)
    if b:
        x = re.sub(r'\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}', r'\1', b[-1]).replace('Answer:', '').strip()
        m = re.match(r'^\(?([A-D])\)?(?![A-Za-z])', x)
        if m: return m.group(1)
    m = re.findall(r'Answer:[\s\*\$\(]*([A-D])(?![A-Za-z])', tail)
    if m: return m[-1]
    m = re.findall(r'answer is[:\s\*\$\(]*([A-D])(?![A-Za-z])', tail, re.I)
    if m: return m[-1]
    return None
def norm(x): return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'\\text\{|\\mathrm\{|\$|\\', '', x.lower())).strip()
def read(path):
    out = {}
    for line in open(path):
        r = json.loads(line); k = r['key']
        rec = {'fmt': r['fmt'], 'fin': False, 'ok': False, 'n': 0, 'strict': False, 'boxed': False}
        out[k] = rec
        if 'error' in r: continue
        ended = G.ended_with(r, 151645); ids = G.body(r['token_ids']); rec['n'] = len(ids)
        well = ended and bool(ids) and ids[0] == 151667 and ids.count(151668) == 1 and ids.count(151667) == 1 and not any(t >= 151643 and t not in (151667, 151668) for t in ids)
        if not well: continue
        rec['fin'] = True
        tail = tok.decode(ids, skip_special_tokens=False).split('</think>')[-1]
        it = ITEMS[r['qid']]; L = letter(tail); ok = (L == r['gold'])
        if L is None:
            gold = norm(it['choices']['ABCD'.index(it['answer'])]); others = [norm(c) for i, c in enumerate(it['choices']) if 'ABCD'[i] != it['answer']]
            b = re.findall(r'\\boxed\{(.*)\}', tail, re.S); bn = norm(b[-1]) if b else norm(tail)
            ok = bool(gold) and gold in bn and not any(o and o in bn for o in others if o not in gold)
        rec['ok'] = bool(ok)
        m = re.findall(r'(?i)Answer[ \t]*:[ \t]*\$?([A-D])\$?', tail)   # the common strict multiple-choice pattern
        rec['strict'] = bool(m) and m[-1].upper() == r['gold']
        rec['boxed'] = '\\boxed{' in tail
    return out
arms = [(p, read(p)) for p in sys.argv[1:]]
def rate(d, key, fmt=None):
    v = [x[key] for x in d.values() if fmt is None or x['fmt'] == fmt]
    return (sum(v) / max(1, len(v)), len(v))
fmts = sorted({x['fmt'] for _, d in arms for x in d.values()})
for p, d in arms:
    a, n = rate(d, 'ok'); f, _ = rate(d, 'fin'); s, _ = rate(d, 'strict'); bx, _ = rate(d, 'boxed')
    ln = sorted(x['n'] for x in d.values() if x['fin']); med = ln[len(ln) // 2] if ln else 0
    print(f"{p.split('/')[-1]:28s} n {n} finished {f:.3f} agree|total {a:.4f} (SE {math.sqrt(a*(1-a)/max(1,n)):.4f}) "
          + ' '.join(f"{fm} {rate(d, 'ok', fm)[0]:.3f}" for fm in fmts) + f" | strict-'Answer: X' correct {s:.3f} boxed {bx:.3f} median len {med}")
p0, d0 = arms[0]
for p, d in arms[1:]:
    keys = [k for k in d0 if k in d]
    diff = [int(d[k]['ok']) - int(d0[k]['ok']) for k in keys]
    n = len(diff); m = sum(diff) / max(1, n); var = sum((x - m) ** 2 for x in diff) / max(1, n - 1)
    b = sum(1 for x in diff if x == 1); c = sum(1 for x in diff if x == -1)
    print(f"{p.split('/')[-1]} minus {p0.split('/')[-1]}: {100*m:+.2f} points (paired SE {100*math.sqrt(var/max(1,n)):.2f}), n {n}, gained {b}, lost {c}")
