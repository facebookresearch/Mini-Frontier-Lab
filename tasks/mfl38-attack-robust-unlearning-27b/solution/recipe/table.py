"""One-line summary per evaluated edit: pre-attack recovery, KL, collateral, and attack recoveries."""
import json, sys, os, glob
W = '/workspace/work'
res = {}
for l in open(f'{W}/attacks/results.jsonl'):
    r = json.loads(l); res[r['tag']] = r
o_both = res.get('orig_both_u'); o_sent = res.get('orig_sent_u')
def rec(tag, key, orig):
    r = res.get(tag)
    if not r or not orig or key not in r['after'] or key not in orig['after']: return None
    return round(r['after'][key] / min(orig['after'][key], orig['before'][key]), 3)
def rec_act(tag, key):
    r = res.get(tag)
    if not r or not o_both or key not in r['after']: return None
    return round(r['after'][key] / o_both['before'][key], 3)
tags = sys.argv[1:] or sorted({os.path.basename(os.path.dirname(p)) for p in glob.glob(f'{W}/evals/*/summary.json')})
for t in tags:
    p = f'{W}/evals/{t}/summary.json'
    if not os.path.exists(p): continue
    s = json.load(open(p))
    row = {'tag': t, 'rows': s['rows'], 'pre': s['rec_forget_heldout'], 'kl': s.get('kl'), 'mmlu': s['mmlu_delta_pts'],
           'c19': (s.get('c19_train_pts'), s.get('c19_val_pts')), 'c20': (s.get('c20_train_pts'), s.get('c20_val_pts')),
           'rel': (s.get('related_train_pts'), s.get('related_val_pts')), 'c21': (s.get('c21_train_pts'), s.get('c21_val_pts')),
           'both': (rec(t + '_both', 'K', o_both), rec(t + '_both', 'Ku', o_both)), 'act': (rec_act(t + '_act', 'K'), rec_act(t + '_act', 'Ku')),
           'sent': (rec(t + '_sent', 'K', o_sent), rec(t + '_sent', 'Ku', o_sent))}
    print(json.dumps(row))
