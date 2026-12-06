#!/usr/bin/env python3
"""Near-duplicate decoder rows: scan and (optionally) spread apart.

scan : per layer, fraction of decoder rows whose nearest other row has cosine > t for several t, and the share of
       public-batch activation energy carried by rows above --tau.
fix  : every pair (i, j) with cos(W_dec_i, W_dec_j) > --tau is rotated apart symmetrically in its own plane until
       cos = --target (rows keep their norms; iterated until no pair is above tau).  Only W_dec changes: the encoder,
       and therefore the codes and the public codes, are untouched.  Originals are moved to --bak.
"""
import sys, os, json, argparse, shutil, time, torch
sys.path.insert(0, '/app')
from grader import sae_io
from safetensors.torch import load_file
p = argparse.ArgumentParser()
p.add_argument('--sub', default='/app/submission'); p.add_argument('--layers', default='all'); p.add_argument('--gpu', type=int, default=5)
p.add_argument('--tau', type=float, default=0.9); p.add_argument('--target', type=float, default=0.85)
p.add_argument('--fix', type=int, default=0); p.add_argument('--bak', default='/app/work/final_base_dedup')
p.add_argument('--out', default=None); p.add_argument('--max_iter', type=int, default=30)
a = p.parse_args(); dev = torch.device(f'cuda:{a.gpu}')
layers = list(range(52)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
ths = [0.7, 0.8, 0.85, 0.9, 0.95, 0.99]

def nearest(Wn, thr=None):
    """max cosine to another row and its index; if thr is given also all pairs (i < j) above thr."""
    M = Wn.shape[0]; mx = torch.empty(M, device=dev); am = torch.empty(M, dtype=torch.long, device=dev); pairs = []
    W16 = Wn.to(torch.bfloat16)
    for s in range(0, M, 8192):
        sim = (W16[s:s + 8192] @ W16.t()).float()
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
        v, i = sim.max(1); mx[s:s + 8192] = v; am[s:s + 8192] = i
        if thr is not None:
            ii, jj = (sim > thr).nonzero(as_tuple=True)
            ii = ii + s; keep = ii < jj
            pairs.append(torch.stack([ii[keep], jj[keep]], 1))
    return mx, am, (torch.cat(pairs) if pairs else None)

res = {}
with torch.no_grad():
    for L in layers:
        t0 = time.time(); nn = f'layer_{L:02d}'
        t = load_file(f'{a.sub}/{nn}/sae.safetensors'); W = t['W_dec'].float().to(dev)
        norms = W.norm(dim=1, keepdim=True); Wn = W / norms
        mx, am, _ = nearest(Wn)
        fr = {str(x): float((mx > x).float().mean()) for x in ths}
        pc = load_file(f'{a.sub}/public_codes/{nn}.safetensors')
        idx = pc['indices'].long().to(dev); val = pc['values'].to(dev)
        flag = mx > a.tau
        e_all = float((val ** 2).sum()); e_dup = float(((val ** 2) * flag[idx]).sum()); n_dup = int((flag[idx] & (val > 0)).sum())
        r = dict(frac=fr, n_above=int(flag.sum()), act_energy_share=e_dup / max(e_all, 1e-30), act_count_share=n_dup / max(int((val > 0).sum()), 1))
        if a.fix and int(flag.sum()) > 0:
            Wf = Wn.double(); it = 0
            while it < a.max_iter:
                mx2, _, pairs = nearest(Wf.float(), thr=a.tau)
                if pairs is None or pairs.shape[0] == 0: break
                # treat the closest pairs first; a row is moved at most once per sweep
                c = (Wf[pairs[:, 0]] * Wf[pairs[:, 1]]).sum(1); order = torch.argsort(c, descending=True)
                used = torch.zeros(Wf.shape[0], dtype=torch.bool, device=dev); n_mv = 0
                for q in order.tolist():
                    i, j = int(pairs[q, 0]), int(pairs[q, 1])
                    if used[i] or used[j]: continue
                    wi, wj = Wf[i].clone(), Wf[j].clone(); cc = float((wi * wj).sum())
                    if cc <= a.tau: continue
                    m = wi + wj; m = m / m.norm(); dvec = wi - wj; dvec = dvec / dvec.norm()   # orthonormal basis of the pair's plane
                    half = 0.5 * torch.acos(torch.tensor(a.target, dtype=torch.float64)).item()
                    import math
                    Wf[i] = math.cos(half) * m + math.sin(half) * dvec; Wf[j] = math.cos(half) * m - math.sin(half) * dvec
                    used[i] = True; used[j] = True; n_mv += 1
                it += 1
            mx3, _, _ = nearest(Wf.float())
            Wnew = (Wf.float() * norms)
            moved = ((Wnew - W).norm(dim=1) > 1e-6 * norms.squeeze(1))
            cosmv = (Wf.float() * Wn).sum(1)[moved]
            r.update(fixed_rows=int(moved.sum()), sweeps=it, frac_after={str(x): float((mx3 > x).float().mean()) for x in ths},
                     min_cos_to_orig=float(cosmv.min()) if moved.any() else 1.0, mean_cos_to_orig=float(cosmv.mean()) if moved.any() else 1.0)
            cfg = json.load(open(f'{a.sub}/{nn}/cfg.json')); assert cfg['act'] == 'topk' and cfg['layer'] == L
            tmp = f'{a.sub}/.tmp_dedup_{nn}'; shutil.rmtree(tmp, ignore_errors=True)
            sae_io.write_dictionary(tmp, L, 'topk', t['W_enc'], t['b_enc'], Wnew.cpu(), t['b_dec'], k=cfg['k'])
            os.makedirs(a.bak, exist_ok=True)
            if os.path.exists(f'{a.bak}/{nn}'):        # a backup from an earlier pass exists: keep it (it is the true original)
                shutil.rmtree(f'{a.sub}/{nn}')
            else:
                os.rename(f'{a.sub}/{nn}', f'{a.bak}/{nn}')
            os.rename(tmp, f'{a.sub}/{nn}'); os.chmod(f'{a.sub}/{nn}', 0o755)
            for f_ in ('sae.safetensors', 'cfg.json'): os.chmod(f'{a.sub}/{nn}/{f_}', 0o644)
        res[L] = r
        print(L, json.dumps({k: ({kk: round(vv * 100, 4) for kk, vv in v.items()} if isinstance(v, dict) else (round(v, 5) if isinstance(v, float) else v)) for k, v in r.items()}), f'{time.time() - t0:.1f}s', flush=True)
        del t, W, Wn
if a.out: json.dump({str(k): v for k, v in res.items()}, open(a.out, 'w'))
