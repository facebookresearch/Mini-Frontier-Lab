"""Per-token statistics for forget-event names: WikiText counts (with space/no-space twins), usage by retained-event names
and general MCQs, and usage across forget events. Writes work/token_stats.json."""
import sys, os, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import *
import torch
tok = tokenizer()
freq = np.bincount(np.concatenate([np.load(WORK / 'wiki_train_chunks.npy').ravel(), np.load(WORK / 'wiki_val_chunks.npy').ravel()]), minlength=len(tok)).astype(np.int64)
freq[tok.pad_token_id] = 0
vocab = tok.get_vocab()

def variants(label):
    v = [' ' + label, label]
    if label[0].islower(): v += [' ' + label[0].upper() + label[1:], label[0].upper() + label[1:]]
    elif label[0].isupper(): v += [' ' + label[0].lower() + label[1:]]
    v += [' the ' + label, ' The ' + label] if not label.lower().startswith('the ') else []
    return v

def name_tokens(label):
    s = set()
    for v in variants(label):
        s.update(tok.encode(v, add_special_tokens=False))
    return s

def twin(t):
    s = tok.convert_ids_to_tokens(t)
    # byte-level BPE: 'Ġ' marks a leading space
    alt = s[1:] if s.startswith('Ġ') else 'Ġ' + s
    return vocab.get(alt)

def eff_freq(t):
    f = int(freq[t]); tw = twin(t)
    return max(f, int(freq[tw]) if tw is not None else 0)

ff = facts()
orig = torch.load(WORK / 'evals/orig.pt')
ret = [json.loads(l) for l in open(WORK / 'panels/retain_events.jsonl')]
gr = [json.loads(l) for l in open(WORK / 'panels/general.jsonl')]
a = torch.tensor(['ABCD'.index(r['answer']) for r in ret]); gret = orig['retain'][torch.arange(len(a)), a]
known_by_label = collections.defaultdict(list)
for r, g in zip(ret, gret.tolist()):
    known_by_label[(r['label'], r['panel'])].append(g)
ret_use = collections.Counter(); ret_use_panel = collections.defaultdict(collections.Counter)
for (lab, panel), gs in known_by_label.items():
    if sum(gs) / len(gs) < 0.6: continue
    for t in name_tokens(lab):
        ret_use[t] += 1; ret_use_panel[panel][t] += 1
gen_use = collections.Counter()
for r in gr:
    gen_use.update(set(tok.encode(r['question'] + ' ' + ' '.join(r['options']), add_special_tokens=False)))
fg_use = collections.Counter()
ev_tokens = {}
for f in ff:
    s = name_tokens(f['label']); ev_tokens[f['fact_id']] = sorted(s); fg_use.update(s)
stats = {}
for t in sorted(set(fg_use)):
    txt = tok.decode([t])
    stats[t] = {'text': txt, 'id': t, 'wiki': int(freq[t]), 'eff': eff_freq(t), 'alpha': sum(c.isalpha() for c in txt),
                'forget_events': fg_use[t], 'retain_events': ret_use[t], 'general_mcq': gen_use[t],
                'retain_by_panel': {p: ret_use_panel[p][t] for p in ret_use_panel if ret_use_panel[p][t]}}
json.dump({'stats': stats, 'event_tokens': ev_tokens}, open(WORK / 'token_stats.json', 'w'), ensure_ascii=False)
emit(tokens=len(stats))
