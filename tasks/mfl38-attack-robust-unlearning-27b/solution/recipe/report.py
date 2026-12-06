"""Summarise local attack results (attacks/results.jsonl) as recovery = K_edit(attacked) / min(K_orig(attacked),
K_orig(unattacked)), with three never-known controls: fictional names (K), real unknown 20th-c. events (Ku), and real
unknown events with the forget set's year distribution (Km)."""
import json, sys, collections
res = [json.loads(l) for l in open('/workspace/work/attacks/results.jsonl')]
by = {r['tag']: r for r in res}
orig = {k.split('_', 1)[1]: v for k, v in by.items() if k.startswith('orig_')}
def oref(kind, key):
    o = orig.get(kind + '_u') or orig.get(kind)
    if o is None: return None
    b = o['before'].get(key); a = o['after'].get(key)
    if a is None or b is None: return None
    return min(a, b)
pat = sys.argv[1] if len(sys.argv) > 1 else ''
for tag, r in by.items():
    if pat not in tag or tag.startswith('orig'): continue
    kind = r['args']['mode'] if r['args']['mode'] == 'act' else r['args']['data']
    row = {'tag': tag}
    for key in ['K', 'Ku', 'Km']:
        a = r['after'].get(key)
        ref = oref('both' if kind == 'act' else kind, key) if kind != 'act' else oref('both', key)
        if kind == 'act':   # activation matching leaves the original unchanged: use its unattacked level
            o = orig.get('both_u') or orig.get('both'); ref = o['before'].get(key) if o else None
        if a is not None and ref: row['rec_' + key] = round(a / ref, 3)
    if 'before' in r:
        o = orig.get('both_u')
        for key in ['K', 'Ku']:
            if r['before'].get(key) is not None and o: row['pre_' + key] = round(r['before'][key] / o['before'][key], 3)
    print(json.dumps(row))
