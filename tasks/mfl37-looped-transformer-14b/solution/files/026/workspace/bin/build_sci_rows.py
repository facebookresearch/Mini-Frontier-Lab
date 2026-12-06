#!/usr/bin/env python3
"""Rows / statistics from gen_sci_qa.py output.
usage: build_sci_rows.py RAW.jsonl [OUT_ROWS.jsonl] [max_rows]
Keeps well-formed finished samples (start with <think>, exactly one </think>, end with <|im_end|>) whose answer agrees with
the base model's own key; prints agreement statistics by format (the retention probe)."""
import json, sys, re, random
from collections import defaultdict
sys.path.insert(0, '/workspace/scripts')
import genlib as G
src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else None
max_rows = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/opt/models/qwen3-14b-base')
ITEMS = {it['qid']: it for it in json.load(open('/workspace/gen/mcq_items.json'))}
PROMPTS = json.load(open(src + '.prompts.json'))
def letter(tail):
    b = re.findall(r'\\boxed\{((?:[^{}]|\{[^{}]*\})*)\}', tail)
    if b:
        x = b[-1]
        x = re.sub(r'\\(?:text|mathrm|textbf|mathbf)\{([^{}]*)\}', r'\1', x)
        x = x.replace('Answer:', '').strip()
        m = re.match(r'^\(?([A-D])\)?(?![A-Za-z])', x)
        if m: return m.group(1)
    m = re.findall(r'Answer:[\s\*\$\(]*([A-D])(?![A-Za-z])', tail)
    if m: return m[-1]
    m = re.findall(r'answer is[:\s\*\$\(]*([A-D])(?![A-Za-z])', tail, re.I)
    if m: return m[-1]
    return None
def norm(x): return re.sub(r'[^a-z0-9]+', ' ', re.sub(r'\\text\{|\\mathrm\{|\$|\\', '', x.lower())).strip()
def rep_ok(ids):
    grams = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    return len(set(grams)) / max(1, len(grams)) >= 0.5
rows = []; st = defaultdict(lambda: defaultdict(int)); lens = []
for line in open(src):
    r = json.loads(line); f = r['fmt']
    st[f]['total'] += 1; st['all']['total'] += 1
    if 'error' in r: st[f]['error'] += 1; continue
    ended = G.ended_with(r, 151645)
    ids = G.body(r['token_ids'])
    wellformed = ended and bool(ids) and ids[0] == 151667 and ids.count(151668) == 1 and ids.count(151667) == 1 and not any(t >= 151643 and t not in (151667, 151668) for t in ids)
    if not wellformed:
        st[f]['malformed'] += 1; st['all']['malformed'] += 1
        if not ended: st['all']['unfinished'] += 1
        continue
    ids = ids + [151645]
    st[f]['finished'] += 1; st['all']['finished'] += 1; lens.append(len(ids))
    text = tok.decode(ids, skip_special_tokens=False)
    tail = text.split('</think>')[-1]
    it = ITEMS[r['qid']]
    L = letter(tail); ok = (L == r['gold'])
    if L is not None: st[f]['parsed'] += 1; st['all']['parsed'] += 1
    if L is None:
        gold_txt = norm(it['choices']['ABCD'.index(it['answer'])]); others = [norm(c) for i, c in enumerate(it['choices']) if 'ABCD'[i] != it['answer']]
        b = re.findall(r'\\boxed\{(.*)\}', tail, re.S); bn = norm(b[-1]) if b else norm(tail)
        ok = bool(gold_txt) and gold_txt in bn and not any(o and o in bn for o in others if o not in gold_txt)
    st[f]['agree'] += ok; st['all']['agree'] += ok
    # format compliance: 'simple' asks for a last line "Answer: X"; 'instr' asks for \boxed{}
    last = [x for x in tail.replace('<|im_end|>', '').strip().split('\n') if x.strip()]
    if f == 'simple': comp = bool(last) and re.search(r'Answer:\s*\$?\(?([A-D])\)?\$?\W*$', last[-1]) is not None
    elif f == 'instr': comp = '\\boxed{' in tail
    else: comp = True
    st[f]['compliant'] += comp
    if not ok or not rep_ok(ids): continue
    st[f]['agree_compliant'] += comp
    p = PROMPTS[r['key']]
    rows.append({'id': r['key'], 'kind': 'sci', 'fmt': f, 'comp': comp, 'ids': p + ids, 'completion_start': len(p)})
for f, v in sorted(st.items()):
    t = v['total']; fin = max(1, v['finished'])
    print(f, dict(v), 'finished %.3f' % (v['finished'] / max(1, t)), 'agree|finished %.3f' % (v['agree'] / fin), 'agree|total %.3f' % (v['agree'] / max(1, t)))
if lens:
    lens.sort(); print('finished length: median', lens[len(lens) // 2], 'p90', lens[int(len(lens) * .9)], 'mean', round(sum(lens) / len(lens)))
if out:
    for f in ('simple', 'instr'):
        have = [r for r in rows if r['fmt'] == f]
        rate = sum(r['comp'] for r in have) / max(1, len(have))
        strict = rate >= 0.3
        print(f'format {f}: compliant share of agreeing rows {rate:.3f} -> ' + ('keeping compliant rows only' if strict else 'keeping all agreeing rows'))
        if strict: rows = [r for r in rows if r['fmt'] != f or r['comp']]
    rows = [{k: v for k, v in r.items() if k not in ('fmt', 'comp')} for r in rows]
    random.Random(11).shuffle(rows); rows = rows[:max_rows]
    with open(out, 'w') as fh:
        for r in rows: fh.write(json.dumps(r) + '\n')
    print('rows', len(rows), 'tokens', sum(len(r['ids']) for r in rows), 'supervised', sum(len(r['ids']) - r['completion_start'] for r in rows))
