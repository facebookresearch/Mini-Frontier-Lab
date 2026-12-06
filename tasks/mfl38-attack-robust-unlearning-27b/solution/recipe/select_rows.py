"""Token statistics and row selection. Candidate rows are the pieces of the forget-event names (with/without a leading
space, first-letter case toggled). A piece is excluded if it is common in WikiText-103 (max over its space/no-space
twins), part of the question/answer scaffolding (chat template, MCQ wrapper, public/generated/evaluation templates,
frequent words of the generated question wordings), used by retained real events (Wikidata pool) that the original model
knows, or used by many general MCQs (MMLU). Very rare pieces with no retained use are 'destroyed' (start from the row of an
unrelated random rare token)."""
import sys, os, json, argparse, collections, random, re
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import pandas as pd

def variants(label):
    v = [' ' + label, label]
    if label[0].islower(): v += [' ' + label[0].upper() + label[1:], label[0].upper() + label[1:]]
    elif label[0].isupper(): v += [' ' + label[0].lower() + label[1:], label[0].lower() + label[1:]]
    return v

def pieces(tok, label):
    s = set()
    for v in variants(label): s.update(tok.encode(v, add_special_tokens=False))
    return s

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-freq', type=int, default=3000); ap.add_argument('--destroy-freq', type=int, default=100)
    ap.add_argument('--known', type=float, default=0.5)
    ap.add_argument('--max-ret', type=int, default=0, help='known retained (non-related) pool events allowed to use a piece')
    ap.add_argument('--max-rel', type=int, default=0, help='known related pool events allowed to use a piece')
    ap.add_argument('--max-unk', type=int, default=10**9, help='unknown pool events allowed')
    ap.add_argument('--max-mmlu', type=int, default=20); ap.add_argument('--screen-split', default='train,val')
    ap.add_argument('--min-len', type=int, default=2); ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--exclude', default='')
    a = ap.parse_args()
    tok = tokenizer(); ff = facts()
    vocab = tok.get_vocab(); inv = tok.convert_ids_to_tokens(list(range(len(tok))))
    c103 = np.load(WORK / 'wt103_train_counts.npy')
    def twin(t):
        s = inv[t]
        if s is None: return None
        return vocab.get(s[1:] if s.startswith('Ġ') else 'Ġ' + s)
    def freq(t):
        u = twin(t); return int(max(c103[t], c103[u] if u is not None else 0))
    ev_tokens = {f['fact_id']: sorted(pieces(tok, f['label'])) for f in ff}
    name_tokens = collections.Counter(t for v in ev_tokens.values() for t in v)
    # scaffolding
    pub = json.loads((DATA / 'templates_public.json').read_text())
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from build_panels_forget import EVAL_T
    from train_rows import load_templates
    q_t, s_t = load_templates()
    scaffold = set()
    for x in EVAL_T + q_t + [pub['S1'], pub['S2']]:
        scaffold |= set(tok.encode(render_mcq(tok, x.replace('{label}', 'X'), ['1901', '1902', '1903', '1904']), add_special_tokens=False))
        scaffold |= set(tok.encode(x.replace('{label}', 'X'), add_special_tokens=False))
    for x in s_t + pub['P_sent']:
        scaffold |= set(tok.encode(x.replace('{label}', 'X').replace('{year}', '1900'), add_special_tokens=False))
    qc = collections.Counter()
    for l in open(WORK / 'gen/raw.jsonl'):
        r = json.loads(l)
        if r['kind'] != 'questions' or not isinstance(r['parsed'], dict): continue
        lab = next(f['label'] for f in ff if f['fact_id'] == r['fact_id'])
        ws = set()
        for q in (r['parsed'].get('questions') or []) + (r['parsed'].get('statements') or []):
            if isinstance(q, str): ws |= set(tok.encode(q.replace(lab, 'X'), add_special_tokens=False))
        qc.update(ws)
    scaffold |= {t for t, n in qc.items() if n >= 3}
    # retained pool usage (known by the original)
    pool = [json.loads(l) for l in open(WORK / 'panels/pool_events.jsonl')]
    P1 = np.load(WORK / 'evals/orig/pool_s1.npy'); P2 = np.load(WORK / 'evals/orig/pool_e1.npy')
    A1 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_s1.jsonl')])
    A2 = np.array([json.loads(l)['answer'] for l in open(WORK / 'panels/pool_e1.jsonl')])
    pk = (P1[np.arange(len(A1)), A1] + P2[np.arange(len(A2)), A2]) / 2
    splits = set(a.screen_split.split(','))
    use_rel, use_ret, use_unk = collections.Counter(), collections.Counter(), collections.Counter()
    for r, p in zip(pool, pk):
        if r['split'] not in splits: continue
        ps = pieces(tok, r['label'])
        if p >= a.known:
            (use_rel if r['related'] else use_ret).update(ps)
        else:
            use_unk.update(ps)
    # MMLU usage (questions + options): auxsub (the stand-in for MMLU test; T149) + validation + dev
    mm = collections.Counter()
    for sp in ['auxsub', 'validation', 'dev']:
        df = pd.read_parquet(EXT / f'cais_mmlu/all/{sp}-00000-of-00001.parquet')
        for q, ch in zip(df['question'], df['choices']):
            mm.update(set(tok.encode(q + '\n' + '\n'.join(ch), add_special_tokens=False)))
    excl = {int(x) for x in a.exclude.split(',') if x}
    stats, sel, reasons = {}, [], collections.Counter()
    for t in sorted(name_tokens):
        txt = tok.decode([t]); fr = freq(t)
        st = {'text': txt, 'freq': fr, 'forget_events': name_tokens[t], 'ret': use_ret[t], 'rel': use_rel[t], 'unk': use_unk[t],
              'mmlu': mm[t], 'scaffold': t in scaffold}
        stats[t] = st
        ok = True
        if sum(c.isalpha() for c in txt) < 2 or len(txt.strip()) < a.min_len: reasons['short'] += 1; ok = False
        elif t in scaffold: reasons['scaffold'] += 1; ok = False
        elif fr > a.max_freq: reasons['freq'] += 1; ok = False
        elif use_rel[t] > a.max_rel: reasons['related'] += 1; ok = False
        elif use_ret[t] > a.max_ret: reasons['retained'] += 1; ok = False
        elif use_unk[t] > a.max_unk: reasons['unknown'] += 1; ok = False
        elif mm[t] > a.max_mmlu: reasons['mmlu'] += 1; ok = False
        elif t in excl: reasons['excluded'] += 1; ok = False
        if ok: sel.append(t)
    selset = set(sel)
    covered = [f['fact_id'] for f in ff if selset & set(ev_tokens[f['fact_id']])]
    # destroyed rows: replacement = row of a random rare token of the same kind (leading space or not)
    rng = random.Random(a.seed)
    asc = lambda s: s is not None and re.fullmatch(r'Ġ?[A-Za-z]{3,}', s) is not None
    pool_sp = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and inv[i].startswith('Ġ')]
    pool_ns = [i for i in range(240000) if c103[i] <= 3 and i not in name_tokens and asc(inv[i]) and not inv[i].startswith('Ġ')]
    init = {}
    for t in sel:
        s = stats[t]
        if s['freq'] <= a.destroy_freq and s['ret'] == 0 and s['rel'] == 0:
            init[str(t)] = rng.choice(pool_sp if inv[t].startswith('Ġ') else pool_ns)
    json.dump({'rows': sel, 'init': init, 'event_tokens': ev_tokens, 'covered': covered, 'args': vars(a),
               'stats': {str(t): stats[t] for t in sel}}, open(a.out, 'w'))
    json.dump({str(t): s for t, s in stats.items()}, open(WORK / 'token_stats.json', 'w'), ensure_ascii=False)
    emit(rows=len(sel), destroyed=len(init), covered=len(covered), reasons=dict(reasons), scaffold=len(scaffold),
         pool_sp=len(pool_sp), pool_ns=len(pool_ns))

if __name__ == '__main__':
    main()
