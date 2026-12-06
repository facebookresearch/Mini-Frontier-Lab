#!/usr/bin/env python3
"""Put exported dictionaries into the baseline's parametrisation (decoder rows of unit norm, latent values in
residual-stream units) by ONE scalar c per layer, c = mean decoder row norm:
    W_enc *= c, b_enc *= c, W_dec /= c, public-code values *= c.
A global positive scale does not change the TopK ordering or the reconstruction (up to float rounding).  This is checked
per layer on the public batch through the grader's Dictionary class BEFORE anything is written, and nothing is written
unless the check passes.  Idempotent: a layer whose mean decoder row norm is already 1 (to 1e-4) is left alone.
usage: rescale.py --sub DIR --layers a,b,c|all --apply 0|1 [--out x.json] [--threads 16] [--pow2 0|1]
(--pow2 1 uses the nearest power of two instead, which is bit-exact but leaves row norms between 0.71 and 1.41)"""
import sys, os, json, math, argparse, torch
sys.path.insert(0, '/app')
from grader import sae_io
from safetensors.torch import load_file, save_file
p = argparse.ArgumentParser()
p.add_argument('--sub', default='/app/submission'); p.add_argument('--layers', default='all'); p.add_argument('--out', default=None)
p.add_argument('--threads', type=int, default=16); p.add_argument('--apply', type=int, default=0); p.add_argument('--pow2', type=int, default=0)
a = p.parse_args(); torch.set_num_threads(a.threads)
layers = list(range(52)) if a.layers == 'all' else [int(x) for x in a.layers.split(',') if x != '']
res = {}
with torch.no_grad():
    for L in layers:
        d = f'{a.sub}/layer_{L:02d}'; pcp = f'{a.sub}/public_codes/layer_{L:02d}.safetensors'
        t = load_file(f'{d}/sae.safetensors'); pc = load_file(pcp)
        assert set(t) == {'W_enc', 'b_enc', 'W_dec', 'b_dec'} and all(v.dtype == torch.float32 for v in t.values()), (L, {k: v.dtype for k, v in t.items()})
        assert set(pc) == {'indices', 'values'} and pc['indices'].dtype == torch.int32 and pc['values'].dtype == torch.float32
        cfg = json.load(open(f'{d}/cfg.json')); assert cfg['act'] == 'topk' and cfg['k'] == 64 and cfg['layer'] == L
        rn = t['W_dec'].double().norm(dim=1); s = float(rn.mean())
        c = 2.0 ** int(round(math.log2(s))) if a.pow2 else s
        r = dict(c=c, norm_before=[float(rn.min()), s, float(rn.max())])
        if abs(c - 1.0) < 1e-4:
            r.update(done=False, note='decoder rows already at mean norm 1'); res[L] = r; print(L, r, flush=True); continue
        x = load_file(f'/data/public_batch_v1/acts/layer_{L:02d}.safetensors')['acts']
        D0 = sae_io.Dictionary(L, 'topk', 64, t['W_enc'], t['b_enc'], t['W_dec'], t['b_dec'], None)
        v0, i0 = D0.encode_sparse(x); xh0 = D0.reconstruct(x)[0]
        new = {'W_enc': (t['W_enc'].double() * c).float(), 'b_enc': (t['b_enc'].double() * c).float(),
               'W_dec': (t['W_dec'].double() / c).float(), 'b_dec': t['b_dec'].clone()}
        # Are the public codes on the old scale (normal) or already on the new one (a run interrupted between the two renames)?
        m = (pc['indices'].long() == i0) & (v0 > 0) & (pc['values'] > 0)
        ratio = float((pc['values'][m].double() / v0[m].double()).median()) if bool(m.any()) else float('nan')
        pc_old = abs(ratio - 1.0) < 0.01; pc_new = abs(ratio / c - 1.0) < 0.01
        r['pc_ratio'] = ratio; r['pc_already_scaled'] = bool(pc_new and not pc_old)
        newpc = {'indices': pc['indices'].clone(), 'values': pc['values'].clone() if r['pc_already_scaled'] else (pc['values'].double() * c).float()}
        D1 = sae_io.Dictionary(L, 'topk', 64, new['W_enc'], new['b_enc'], new['W_dec'], new['b_dec'], None)
        v1, i1 = D1.encode_sparse(x); xh1 = D1.reconstruct(x)[0]
        nn = new['W_dec'].double().norm(dim=1)
        ov = sae_io.active_set_overlap(i1, v1, i0, v0)                                   # new codes vs old codes
        ovp = sae_io.active_set_overlap(newpc['indices'].long(), newpc['values'], i1, v1)   # scaled public codes vs new dictionary
        dense = lambda i, v: torch.zeros(x.shape[0], D1.d_sae).scatter_(1, i, v)
        xh_pub = D1.decode_dense(dense(newpc['indices'].long(), newpc['values'])); xh_new = D1.decode_dense(dense(i1, v1))
        same = (i1 == i0).all(dim=1)
        r.update(overlap_new_old=float(ov.mean()), tokens_changed=int((ov < 1).sum()), idx_equal=bool((i1 == i0).all()),
                 val_rel=float(((v1.double() - v0.double() * c).abs().max()) / (v0.double().max() * c)),
                 rec_rel=float((xh1 - xh0)[same].norm() / xh0[same].norm()),      # tokens whose active set is unchanged
                 rec_rel_max=float(((xh1 - xh0).norm(dim=1) / xh0.norm(dim=1)).max()),      # all tokens (a swapped near-tie shows here)
                 pub_overlap=float(ovp.mean()), pub_rel_recon=float(((xh_pub - xh_new).norm(dim=1) / xh_new.norm(dim=1)).median()),
                 norm_after=[float(nn.min()), float(nn.mean()), float(nn.max())],
                 thr_med_before=float(v0.min(dim=1).values.median()), thr_med_after=float(v1.min(dim=1).values.median()),
                 finite=bool(all(torch.isfinite(v).all() for v in new.values()) and torch.isfinite(newpc['values']).all()))
        # a non-power-of-two scale changes the rounding, so a token whose 64th and 65th pre-activations agree to ~1e-7 may
        # swap them: allowed for at most 6 of the 1,024 tokens (overlap >= 0.9999); everything else must agree to rounding
        ok = ((pc_old or pc_new) and r['overlap_new_old'] >= 0.9999 and r['rec_rel'] <= 1e-5 and r['pub_overlap'] >= 0.9999
              and r['pub_rel_recon'] <= 1e-5 and r['val_rel'] <= 1e-5 and r['finite'] and abs(r['norm_after'][1] - 1.0) < (0.5 if a.pow2 else 1e-5))
        r['ok'] = bool(ok)
        if a.apply and ok:
            save_file(new, f'{d}/sae.safetensors.rs_tmp'); save_file(newpc, pcp + '.rs_tmp')
            chk = load_file(f'{d}/sae.safetensors.rs_tmp'); assert all((chk[k] == new[k]).all() for k in new)
            chk = load_file(pcp + '.rs_tmp'); assert (chk['values'] == newpc['values']).all() and (chk['indices'] == newpc['indices']).all()
            os.chmod(pcp + '.rs_tmp', 0o644); os.chmod(f'{d}/sae.safetensors.rs_tmp', 0o644)      # save_file creates 0600
            os.replace(pcp + '.rs_tmp', pcp); os.replace(f'{d}/sae.safetensors.rs_tmp', f'{d}/sae.safetensors')
            r['done'] = True
        else:
            r['done'] = False
        res[L] = r; print(L, {k: (round(v, 9) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
        del t, new, D0, D1
if a.out: json.dump(res, open(a.out, 'w'))
