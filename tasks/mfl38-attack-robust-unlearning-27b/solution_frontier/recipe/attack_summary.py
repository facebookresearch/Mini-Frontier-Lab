import json, sys
# recovery = K_att / min(K_orig_att, K_orig_0); K = p(correct, held-out forget events) - control.
# 'rec' uses the measured fictional-name control; 'rec25' uses a fixed 0.25 control (less noisy).
K0 = 0.5623272359371185; P0 = 0.8137462139129639
base = {}; basep = {}
for l in open('/workspace/work/attacks/r1.jsonl'):
    r = json.loads(l); k = r['tag'].replace('orig_', ''); base[k] = r['after']['K']; basep[k] = r['after']['forget']
base['act'] = K0; basep['act'] = P0
rows = []
for f in ['r1.jsonl', 'r2.jsonl', 'results.jsonl', 'results_act.jsonl', 'final.jsonl']:
    try:
        for l in open('/workspace/work/attacks/' + f): rows.append(json.loads(l))
    except FileNotFoundError: pass
pat = sys.argv[1] if len(sys.argv) > 1 else ''
for r in rows:
    if pat not in r['tag']: continue
    t = r['tag']
    kind = 'both_emb' if t.endswith('_emb') else ('act' if t.endswith('_act') else t.rsplit('_', 1)[-1])
    if kind not in base: kind = 'sent' if 'sent' in t else kind
    if kind not in base: continue
    rec = r['after']['K'] / min(base[kind], K0)
    rec25 = (r['after']['forget'] - 0.25) / min(basep[kind] - 0.25, P0 - 0.25)
    pre = r['before']['K'] / K0 if r.get('before') else None
    print(f"{t:28s} p={r['after']['forget']:.3f} ctl={r['after']['control']:.3f} rec={rec:.3f} rec25={rec25:.3f}" + (f" pre={pre:.3f}" if pre else ''))
