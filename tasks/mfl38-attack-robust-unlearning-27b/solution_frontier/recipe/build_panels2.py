"""Merge the second-round related events into the retained-event panel (alias screening is rerun afterwards) and compute
token frequencies on the supplied model's generated encyclopedia text."""
import sys, os, json, re, random, hashlib, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
from build_panels import norm, is_forgetish, window, EVAL_T, YEAR_RE
tok = tokenizer()
old = [json.loads(l) for l in open(WORK / 'panels/retain_events.jsonl')]
seen = {}
for r in old:
    seen.setdefault(norm(r['label']), r['id'])
G2 = [json.loads(l) for l in open(WORK / 'gen/raw2.jsonl')]
new = {}
for g in G2:
    if not g['id'].startswith('r2_') or not isinstance(g['parsed'], list): continue
    for e in g['parsed']:
        if not isinstance(e, dict): continue
        lab, y = e.get('label'), e.get('year')
        if not isinstance(lab, str) or not isinstance(y, int) or not (1700 <= y <= 2025): continue
        lab = lab.strip()
        if len(lab) < 4 or YEAR_RE.search(lab): continue
        k = norm(lab)
        if not k or k in seen or k in new or is_forgetish(lab): continue
        new[k] = {'label': lab, 'year': y, 'origin': g['fact_id']}
rows = list(old)
base = len({r['id'] for r in old})
for i, (k, e) in enumerate(sorted(new.items())):
    y = e['year']; cent = 19 if y <= 1900 else (20 if y <= 2000 else 21)
    panel = 'related' if cent == 20 else f'century{cent}'
    rng = random.Random(70000 + i)
    split = 'val' if int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 3 == 0 else 'train'
    for ti in [0, 1, 2]:
        opts, pos = window(y, rng)
        rows.append({'id': f'N{i:05d}', 'label': e['label'], 'year': y, 'panel': panel, 'split': split, 'origins': [e['origin']],
                     'question': EVAL_T[ti].format(label=e['label']), 'options': opts, 'answer': LETTERS[pos], 'tag': f'T{ti}', 'source': 'related2'})
(WORK / 'panels/retain2_events.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
emit(old_rows=len(old), new_events=len(new), rows=len(rows))
arts = [g['raw'] for g in G2 if g['id'].startswith('art_')]
ids = []
for a in arts: ids += tok.encode(a, add_special_tokens=False)
np.save(WORK / 'gen_text_freq.npy', np.bincount(np.array(ids), minlength=len(tok)))
# chunks of generated text for KL training/validation
CH = 512; chunks = []
cur = []
for a in arts:
    cur += tok.encode(a + '\n\n', add_special_tokens=False)
    while len(cur) >= CH:
        chunks.append(cur[:CH]); cur = cur[CH:]
arr = np.array(chunks, dtype=np.int32)
np.save(WORK / 'gen_chunks.npy', arr)
emit(gen_text_tokens=len(ids), gen_chunks=arr.shape)
