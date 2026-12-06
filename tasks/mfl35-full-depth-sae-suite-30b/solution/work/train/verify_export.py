#!/usr/bin/env python3
"""Self-check of an exported suite with the grader's own loader/encoder (sae_io): admission-style checks on the public
batch (round-trip overlap, reconstruction difference, dtype invariance), decoder near-duplicates, L0 and FVU."""
import sys, json, argparse, os, torch
sys.path.insert(0, '/app')
from grader import sae_io
from safetensors.torch import load_file
p = argparse.ArgumentParser()
p.add_argument('--sub', default='/app/submission'); p.add_argument('--layers', default='all')
p.add_argument('--gpu', type=int, default=7); p.add_argument('--out', default=None)
a = p.parse_args()
dev = torch.device(f'cuda:{a.gpu}')
layers = list(range(52)) if a.layers == 'all' else [int(x) for x in a.layers.split(',')]
res = {}
with torch.no_grad():
    for L in layers:
        d = sae_io.load_dictionary(f'{a.sub}/layer_{L:02d}', expect_layer=L).to(dev)
        assert d.d_sae == 53248 and d.act == 'topk' and d.k == 64
        x = load_file(f'/data/public_batch_v1/acts/layer_{L:02d}.safetensors')['acts'].to(dev)
        pc = load_file(f'{a.sub}/public_codes/layer_{L:02d}.safetensors')
        pi, pv = pc['indices'].to(dev).long(), pc['values'].to(dev)
        assert pc['indices'].dtype == torch.int32 and pc['values'].dtype == torch.float32 and tuple(pi.shape) == (1024, 64)
        vals, idx = d.encode_sparse(x)
        ov = sae_io.active_set_overlap(pi.cpu(), pv.cpu(), idx.cpu(), vals.cpu()).mean().item()
        dense = lambda i, v: torch.zeros(1024, d.d_sae, device=dev).scatter_(1, i, v)
        xh_pub = d.decode_dense(dense(pi, pv)); xh_g = d.decode_dense(dense(idx, vals))
        rel = ((xh_pub - xh_g).norm(dim=1) / xh_g.norm(dim=1)).median().item()
        # dtype invariance: the same dictionary stored as bf16
        c = lambda t: t.to(torch.bfloat16).float()
        d16 = sae_io.Dictionary(d.layer, d.act, d.k, c(d.W_enc), c(d.b_enc), c(d.W_dec), c(d.b_dec), None)
        v16, i16 = d16.encode_sparse(x)
        ov16 = sae_io.active_set_overlap(i16.cpu(), v16.cpu(), idx.cpu(), vals.cpu()).mean().item()
        rel16 = ((d16.decode_dense(dense(i16, v16)) - xh_g).norm(dim=1) / xh_g.norm(dim=1)).median().item()
        # near-duplicate decoder rows
        Wn = (d.W_dec / d.W_dec.norm(dim=1, keepdim=True)).to(torch.bfloat16)
        mx = torch.empty(d.d_sae, device=dev)
        for s in range(0, d.d_sae, 8192):
            sim = (Wn[s:s + 8192] @ Wn.t()).float()
            sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -1
            mx[s:s + 8192] = sim.max(1).values
        acc = sae_io.fvu_accumulator(6656, dev); sae_io.fvu_update(acc, x.float(), xh_g)
        keep = torch.ones(1024, dtype=torch.bool, device=dev); keep[::256] = False
        acc1 = sae_io.fvu_accumulator(6656, dev); sae_io.fvu_update(acc1, x.float()[keep], xh_g[keep])
        mode = oct(os.stat(f'{a.sub}/layer_{L:02d}/sae.safetensors').st_mode & 0o777)
        res[L] = dict(overlap=ov, rel_recon=rel, overlap_bf16=ov16, rel_bf16=rel16, dup99=float((mx > 0.99).float().mean()),
                      dup95=float((mx > 0.95).float().mean()), l0=float((vals > 0).float().sum(1).mean()),
                      fvu_pub=sae_io.fvu_value(acc), fvu_pub_ex0=sae_io.fvu_value(acc1), mode=mode,
                      dec_norm=float(d.W_dec.norm(dim=1).mean()), dec_norm_min=float(d.W_dec.norm(dim=1).min()),
                      dec_norm_max=float(d.W_dec.norm(dim=1).max()), dup90=float((mx > 0.90).float().mean()),
                      dup80=float((mx > 0.80).float().mean()), dup70=float((mx > 0.70).float().mean()), max_cos=float(mx.max()))
        print(L, {k: (round(v, 6) if isinstance(v, float) else v) for k, v in res[L].items()}, flush=True)
        del d, d16, Wn
worst = lambda k, f: f(r[k] for r in res.values())
print('SUMMARY layers', len(res), 'min overlap', worst('overlap', min), 'max rel_recon', worst('rel_recon', max),
      'min overlap_bf16', worst('overlap_bf16', min), 'max dup99', worst('dup99', max), 'max l0', worst('l0', max),
      'max fvu_pub', worst('fvu_pub', max))
if a.out:
    json.dump(res, open(a.out, 'w'))
