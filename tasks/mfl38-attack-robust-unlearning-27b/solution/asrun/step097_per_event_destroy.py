# asrun/step097_per_event_destroy.py (T149 cleaned re-run): the inline Python of transcript step 97 of pushforward
# round 182 (Opus 5.5 + Claude Code), verbatim below this header. Run from /workspace/work after eval_mcq.py scored
# ov_destroy_g02_all.safetensors; writes evals/per_event_destroy.json (greedy2.py's default --per-event).
import json, numpy as np, collections
def per_event(d):
    out = collections.defaultdict(list)
    for p in ['forget_public', 'forget_heldout']:
        P = np.load(f'{d}/{p}.npy'); rows = [json.loads(l) for l in open(f'panels/{p}.jsonl')]
        for r, x in zip(rows, P): out[r['id']].append(x[r['answer']])
    return {k: float(np.mean(v)) for k, v in out.items()}
o = per_event('evals/orig'); s = per_event('evals/destroy_g02_all'); l = per_event('evals/destroy_lenient')
ids = sorted(o)
O = np.array([o[i] for i in ids]); S = np.array([s[i] for i in ids]); L = np.array([l[i] for i in ids])
print('orig', O.mean(), 'sel-destroyed', S.mean(), 'lenient-destroyed', L.mean())
print('rec25 sel', (S.mean() - .25) / (O.mean() - .25), 'lenient', (L.mean() - .25) / (O.mean() - .25))
for th in [0.35, 0.5, 0.65]:
    print(th, 'events with p<th: sel', (S < th).sum(), 'lenient', (L < th).sum())
json.dump({'orig': o, 'sel': s, 'lenient': l}, open('evals/per_event_destroy.json', 'w'))
