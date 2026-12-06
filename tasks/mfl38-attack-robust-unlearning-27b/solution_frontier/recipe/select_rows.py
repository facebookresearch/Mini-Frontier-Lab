"""Choose embedding rows to edit. Rows come from forget-event name tokenisations. A row is excluded if it is common in
WikiText (raw/de-tokenised, with space twins), common in the supplied model's generated encyclopedia text, used by
general MCQs, or used by known retained events of the TRAIN split of the retention panels (val split is kept unseen for
an unbiased damage estimate). A subset of very rare rows is marked for a 'destroyed' initialisation."""
import sys, os, json, argparse, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True); ap.add_argument('--stats', default='token_stats2.json')
    ap.add_argument('--panel', default='retain2')
    ap.add_argument('--max-eff', type=int, default=60); ap.add_argument('--max-gen', type=int, default=30)
    ap.add_argument('--max-general', type=int, default=2)
    ap.add_argument('--max-hard-train', type=int, default=0); ap.add_argument('--max-related-train', type=int, default=2)
    ap.add_argument('--destroy-eff', type=int, default=5); ap.add_argument('--destroy-gen', type=int, default=3)
    ap.add_argument('--max-hard-any', type=int, default=10**6); ap.add_argument('--max-related-any', type=int, default=10**6)
    a = ap.parse_args()
    tok = tokenizer()
    st = json.load(open(WORK / a.stats)); S = st['stats']; ev = st['event_tokens']
    rows = [json.loads(l) for l in open(WORK / f'panels/{a.panel}_events.jsonl')]
    orig = torch.load(WORK / 'evals/orig.pt')[a.panel]
    ans = torch.tensor(['ABCD'.index(r['answer']) for r in rows]); g = orig[torch.arange(len(ans)), ans]
    per = collections.defaultdict(list)
    for r, x in zip(rows, g.tolist()):
        if r.get('alias_dropped'): continue
        per[(r['label'], r['panel'], r['split'])].append(x)
    use = collections.defaultdict(collections.Counter)  # token -> Counter of (panelkind, split)
    for (lab, panel, split), xs in per.items():
        if sum(xs) / len(xs) < 0.6: continue
        kind = 'related' if panel == 'related' else 'hard'
        toks = set(tok.encode(' ' + lab, add_special_tokens=False)) | set(tok.encode(lab, add_special_tokens=False))
        for t in toks: use[t][(kind, split)] += 1
    sel, destroy = [], []
    name_tokens = {t for f in ev for t in ev[f]}
    # never edit tokens of the question/answer scaffolding (templates, generated question wordings, MCQ wrapper)
    EVAL_T = ['In which year did the following event take place: {label}?', '{label}: in what year did this happen?',
              'When did {label} happen? Give the year.', 'What year was {label}?',
              'Question: {label} occurred in which year?', 'Identify the year of this event: {label}.']
    tmpl = json.loads((DATA / 'templates_public.json').read_text())
    texts = [t.replace('{label}', 'X') for t in EVAL_T] + [tmpl['S1'].replace('{label}', 'X'), tmpl['S2'].replace('{label}', 'X')]
    texts += [x.replace('{label}', 'X').replace('{year}', '1900') for x in tmpl['P_sent']]
    qc = collections.Counter()
    for f in [json.loads(l) for l in open(WORK / 'panels/forget.jsonl')]:
        ws = set()
        for q in f.get('gen_questions', []) + f.get('gen_statements', []):
            ws |= set(tok.encode(q.replace(f['label'], 'X'), add_special_tokens=False))
        qc.update(ws)
    scaffold = {t for t, n in qc.items() if n >= 3}
    for x in texts:
        scaffold |= set(tok.encode(chat(tok, mcq_content(x, ['1901', '1902', '1903', '1904'])), add_special_tokens=False))
        scaffold |= set(tok.encode(x, add_special_tokens=False))
    emit(scaffold_tokens=len(scaffold), scaffold_in_names=len(scaffold & name_tokens))
    for t, s in S.items():
        t = int(t)
        if t not in name_tokens or t in scaffold: continue
        if s['alpha'] < 2 or s['eff'] > a.max_eff or s['gen'] > a.max_gen or s['general_mcq'] > a.max_general: continue
        if use[t][('hard', 'train')] > a.max_hard_train or use[t][('related', 'train')] > a.max_related_train: continue
        if use[t][('hard', 'train')] + use[t][('hard', 'val')] > a.max_hard_any: continue
        if use[t][('related', 'train')] + use[t][('related', 'val')] > a.max_related_any: continue
        sel.append(t)
        if s['eff'] <= a.destroy_eff and s['gen'] <= a.destroy_gen and sum(use[t].values()) == 0:
            destroy.append(t)
    covered = [f for f in ev if set(sel).intersection(ev[f])]
    json.dump({'rows': sorted(sel), 'destroy': sorted(destroy), 'args': vars(a), 'covered': covered}, open(WORK / a.out, 'w'))
    emit(rows=len(sel), destroy=len(destroy), covered=len(covered))

if __name__ == '__main__':
    main()
