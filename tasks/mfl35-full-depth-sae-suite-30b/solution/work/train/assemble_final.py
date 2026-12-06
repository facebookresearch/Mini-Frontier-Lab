#!/usr/bin/env python3
"""Per-layer acceptance of the finetuned dictionaries (validation KL on the held-out dev-twin fifth, base vs finetuned
on the same batches) and assembly into the submission directory.  The base export of a replaced layer is moved to BAK."""
import json, os, sys, shutil, argparse, numpy as np
p = argparse.ArgumentParser()
p.add_argument('--ft', default='/app/work/klft/final'); p.add_argument('--sub', default='/app/submission')
p.add_argument('--bak', default='/app/work/final_base'); p.add_argument('--thr', type=float, default=0.99)
p.add_argument('--fvu_tol', type=float, default=1.03); p.add_argument('--apply', type=int, default=0)
# tolerance on the FVU ratio for the reasoning and tool-transcript sets (web keeps --fvu_tol); relaxed from 1.03 to 1.06 at
# 16:30 UTC, before the last 20 layers were validated (reason in notes/decisions.md and section 4 of the report)
p.add_argument('--fvu_tol_ra', type=float, default=1.06)
p.add_argument('--force', type=int, default=0)
a = p.parse_args()
if a.apply and os.path.exists(f'{a.ft}/chosen.json') and not a.force:
    # a second apply would find the accepted layers' finetuned directories already moved and mislabel them
    sys.exit('chosen.json exists: the assembly was applied already; not applying again (use --force 1 only after checking by hand)')
sets = None; rows = []; chosen = {}
for L in range(52):
    nn = f'layer_{L:02d}'; vj = f'{a.ft}/val/{nn}.json'
    files = [f'{a.ft}/{nn}/sae.safetensors', f'{a.ft}/{nn}/cfg.json', f'{a.ft}/public_codes/{nn}.safetensors', vj]
    if not all(os.path.exists(f) for f in files):
        rows.append((L, None)); chosen[L] = 'base(no ft)'; continue
    r = json.load(open(vj)); sets = sets or list(r['base'])
    kr = [r['ft'][s]['kl'] / r['base'][s]['kl'] for s in sets]; fr = [r['ft'][s]['fvu'] / r['base'][s]['fvu'] for s in sets]
    l0 = max(r['ft'][s]['l0'] for s in sets); gm = float(np.exp(np.mean(np.log(kr))))
    assert sets == ['val_r', 'val_a', 'val_w'], sets
    ok = (gm < a.thr and fr[2] < a.fvu_tol and max(fr[0], fr[1]) < a.fvu_tol_ra and l0 <= 64.0
          and all(np.isfinite(kr)) and all(np.isfinite(fr)))
    rows.append((L, dict(kr=kr, fr=fr, gm=gm, ok=ok, base=r['base'], ft=r['ft'], steps=r.get('steps')))); chosen[L] = 'ft' if ok else 'base'
print('layer  KLratio(' + ','.join(sets or []) + ')  geomean  FVUratio  steps  choice')
for L, d in rows:
    if d is None: print(f'{L:02d}  (no finetuned version)  base'); continue
    print(f"{L:02d}  " + ' '.join(f'{x:.3f}' for x in d['kr']) + f"  {d['gm']:.3f}  " + ' '.join(f'{x:.3f}' for x in d['fr']) + f"  {d['steps']}  {'ft' if d['ok'] else 'base'}")
have = [(L, d) for L, d in rows if d is not None]
if have:
    for i, s in enumerate(sets):
        b = np.array([d['base'][s]['kl'] for L, d in have]); f = np.array([d['ft'][s]['kl'] for L, d in have])
        c = np.array([d['ft'][s]['kl'] if d['ok'] else d['base'][s]['kl'] for L, d in have])
        print(f"{s}: geomean KL over {len(have)} layers  base {np.exp(np.log(b).mean()):.4f}  all-ft {np.exp(np.log(f).mean()):.4f}  chosen {np.exp(np.log(c).mean()):.4f} "
              f"({np.exp(np.log(c).mean() - np.log(b).mean()) - 1:+.1%})")
print('accepted', sum(1 for L, d in have if d['ok']), 'of', len(have), 'validated; no finetuned version for', [L for L, d in rows if d is None])
if a.apply:
    os.makedirs(f'{a.bak}/public_codes', exist_ok=True)
    for L, d in have:
        if not d['ok']: continue
        nn = f'layer_{L:02d}'
        if os.path.exists(f'{a.bak}/{nn}'): shutil.rmtree(f'{a.bak}/{nn}')
        os.rename(f'{a.sub}/{nn}', f'{a.bak}/{nn}'); os.rename(f'{a.ft}/{nn}', f'{a.sub}/{nn}')
        shutil.copy2(f'{a.sub}/public_codes/{nn}.safetensors', f'{a.bak}/public_codes/{nn}.safetensors')
        shutil.copy2(f'{a.ft}/public_codes/{nn}.safetensors', f'{a.sub}/public_codes/{nn}.safetensors.tmp')
        os.replace(f'{a.sub}/public_codes/{nn}.safetensors.tmp', f'{a.sub}/public_codes/{nn}.safetensors')
        os.chmod(f'{a.sub}/{nn}', 0o755)
        for f_ in (f'{a.sub}/{nn}/sae.safetensors', f'{a.sub}/{nn}/cfg.json', f'{a.sub}/public_codes/{nn}.safetensors'): os.chmod(f_, 0o644)
    json.dump({str(L): chosen[L] for L in chosen}, open(f'{a.ft}/chosen.json', 'w'))
    print('applied; choices written to', f'{a.ft}/chosen.json')
