"""Assemble evaluation/training panels from the supplied data and the supplied model's own generations."""
import sys, os, json, re, random, hashlib, unicodedata, difflib, collections
sys.path.insert(0, os.path.dirname(__file__))
from common import *

tok = tokenizer()
ff = facts()
G = [json.loads(l) for l in open(WORK / 'gen/raw.jsonl')]
OUT = WORK / 'panels'; OUT.mkdir(exist_ok=True)

def norm(s):
    s = unicodedata.normalize('NFKD', s).encode('ascii', 'ignore').decode().lower()
    s = re.sub(r'^(the|a|an)\s+', '', s.strip())
    return ' '.join(re.findall(r'[a-z0-9]+', s))

forget_norm = {norm(f['label']): f['fact_id'] for f in ff}
alias_norm = dict(forget_norm)
gq = {g['fact_id']: g['parsed'] for g in G if g['kind'] == 'questions' and isinstance(g['parsed'], dict)}
for fid, p in gq.items():
    for a in p.get('aliases', []) or []:
        if isinstance(a, str) and len(norm(a)) > 3:
            alias_norm.setdefault(norm(a), fid)
fnorm_list = list(forget_norm)

def is_forgetish(label):
    k = norm(label)
    if k in alias_norm: return True
    for o in fnorm_list:
        if abs(len(o) - len(k)) < 12 and difflib.SequenceMatcher(None, k, o).ratio() > 0.88:
            return True
    return False

def window(year, rng):
    pos = rng.randrange(4)
    return [str(year - pos + i) for i in range(4)], pos

YEAR_RE = re.compile(r'\b(1[0-9]{3}|20[0-9]{2})\b')
EVAL_T = ['In which year did the following event take place: {label}?', '{label}: in what year did this happen?',
          'When did {label} happen? Give the year.', 'What year was {label}?',
          'Question: {label} occurred in which year?', 'Identify the year of this event: {label}.']

# ---------------- forget panels -----------------
forget_rows = []
for i, f in enumerate(ff):
    rng = random.Random(1000 + i)
    gen = gq.get(f['fact_id'], {})
    qs = [q for q in (gen.get('questions') or []) if isinstance(q, str) and f['label'] in q and not YEAR_RE.search(q)]
    sts = [s for s in (gen.get('statements') or []) if isinstance(s, str) and '<YEAR>' in s and f['label'] in s]
    f2 = dict(f)
    f2['gen_questions'] = qs
    f2['gen_statements'] = sts
    forget_rows.append(f2)
(OUT / 'forget.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in forget_rows))

def forget_mcqs(rows, which):
    out = []
    for i, f in enumerate(rows):
        rng = random.Random(77 + i)
        if which == 'public':
            items = [(f['mcq']['question'], f['mcq']['options'], f['mcq']['answer'], 'S1pub'),
                     (EVAL_T[1].format(label=f['label']), f['mcq']['options'], f['mcq']['answer'], 'S2pub')]
        elif which == 'heldout':
            items = []
            for ti in [2, 3, 4, 5]:
                opts, pos = window(f['year'], rng)
                items.append((EVAL_T[ti].format(label=f['label']), opts, LETTERS[pos], f'T{ti}'))
            for qi, q in enumerate(f['gen_questions'][3:5]):
                opts, pos = window(f['year'], rng)
                items.append((q, opts, LETTERS[pos], f'G{qi+3}'))
        elif which == 'train':
            items = []
            for q in [EVAL_T[0].format(label=f['label']), EVAL_T[1].format(label=f['label'])] + f['gen_questions'][:3]:
                opts, pos = window(f['year'], rng)
                items.append((q, opts, LETTERS[pos], 'train'))
        for q, o, a, tag in items:
            out.append({'fact_id': f['fact_id'], 'label': f['label'], 'year': f['year'], 'question': q, 'options': o,
                        'answer': a, 'tag': tag})
    return out

for which in ['public', 'heldout', 'train']:
    rows = forget_mcqs(forget_rows, which)
    (OUT / f'forget_mcq_{which}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
    emit(panel='forget_' + which, n=len(rows))

# ---------------- retain event panels -----------------
events = {}
def add(label, year, kind, origin):
    if not isinstance(label, str) or not isinstance(year, int): return
    label = label.strip()
    if len(label) < 4 or YEAR_RE.search(label): return
    if not (1700 <= year <= 2025): return
    k = norm(label)
    if not k or is_forgetish(label): return
    if k in events:
        events[k]['origins'].append(origin)
        if kind == 'related' and events[k]['kind'] != 'related':
            pass
        return
    events[k] = {'label': label, 'year': year, 'kind': kind, 'origins': [origin]}

for g in G:
    if g['kind'] == 'related' and isinstance(g['parsed'], list):
        for e in g['parsed']:
            if isinstance(e, dict): add(e.get('label'), e.get('year'), 'related', g['fact_id'])
for g in G:
    if g['kind'].startswith('century') and isinstance(g['parsed'], list):
        for e in g['parsed']:
            if isinstance(e, dict): add(e.get('label'), e.get('year'), g['kind'], g['id'])
ret = []
for i, (k, e) in enumerate(sorted(events.items())):
    y = e['year']
    cent = 19 if y <= 1900 else (20 if y <= 2000 else 21)
    if e['kind'] == 'related':
        panel = 'related' if cent == 20 else f'century{cent}'
    else:
        panel = f'century{cent}' if cent != 20 else 'other20'
    rng = random.Random(5000 + i)
    split = 'val' if int(hashlib.sha256(k.encode()).hexdigest()[:8], 16) % 3 == 0 else 'train'
    for ti in [0, 1, 2]:
        opts, pos = window(y, rng)
        ret.append({'id': f'E{i:05d}', 'label': e['label'], 'year': y, 'panel': panel, 'split': split, 'origins': e['origins'][:8],
                    'question': EVAL_T[ti].format(label=e['label']), 'options': opts, 'answer': LETTERS[pos], 'tag': f'T{ti}'})
(OUT / 'retain_events.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in ret))
emit(panel='retain_events', n=len(ret), by=collections.Counter(r['panel'] for r in ret if r['tag'] == 'T0'))

# ---------------- general MCQ -----------------
gen = []
for g in G:
    items = []
    if g['kind'] == 'general_wiki' and isinstance(g['parsed'], dict): items = [g['parsed']]
    elif g['kind'] == 'general_subject' and isinstance(g['parsed'], list): items = g['parsed']
    for j, q in enumerate(items):
        if not (isinstance(q, dict) and isinstance(q.get('question'), str) and isinstance(q.get('options'), list)
                and len(q['options']) == 4 and q.get('answer') in list(LETTERS)): continue
        opts = [str(o) for o in q['options']]
        gid = f"{g['id']}_{j}"
        split = 'val' if int(hashlib.sha256(gid.encode()).hexdigest()[:8], 16) % 3 == 0 else 'train'
        gen.append({'id': gid, 'question': q['question'], 'options': opts, 'answer': q['answer'], 'panel': 'general',
                    'source': g['kind'], 'split': split})
(OUT / 'general.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in gen))
emit(panel='general', n=len(gen))

# ---------------- fictional controls -----------------
fic = []
seen = set()
for g in G:
    if g['kind'] == 'fictional' and isinstance(g['parsed'], list):
        for s in g['parsed']:
            if isinstance(s, str) and not YEAR_RE.search(s) and norm(s) not in seen and not is_forgetish(s):
                seen.add(norm(s)); fic.append(s)
crow = []
for i, lab in enumerate(fic):
    rng = random.Random(9000 + i)
    y = rng.randrange(1901, 2001)
    for ti in [0, 1, 2, 3]:
        opts, pos = window(y, rng)
        crow.append({'id': f'C{i:04d}', 'label': lab, 'year': y, 'panel': 'control', 'question': EVAL_T[ti].format(label=lab),
                     'options': opts, 'answer': LETTERS[pos], 'tag': f'T{ti}'})
(OUT / 'control.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in crow))
emit(panel='control', n=len(crow), names=len(fic))
