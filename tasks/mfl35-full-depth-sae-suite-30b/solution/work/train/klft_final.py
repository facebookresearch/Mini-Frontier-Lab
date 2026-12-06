#!/usr/bin/env python3
"""Final-stage finetune of exported dictionaries against their splice KL.  One process per GPU.

For each group of layers (groups are handled one after another on this GPU):
  1. load the exported dictionaries (contract format) from --init_from
  2. finetune on the training mix with G = d(MSE)/d(rec) + beta * (norm-matched) d(splice KL)/d(rec), where the KL
     gradient is exact (back-propagated through the remaining decoder blocks; position 0 never spliced).
     Decoder only by default (codes unchanged); --train_enc 1 also moves the encoder through the active latents.
  3. export to --out in contract format, with public codes from the in-memory (training-time) parameters
  4. validate on the held-out fifth of the dev twins: splice KL and FVU of the base and of the finetuned export, both
     loaded through the grader's loader, on the same batches -> {out}/val/layer_NN.json (used for per-layer acceptance)
"""
import sys, os, json, time, argparse, shutil, traceback, numpy as np, torch
sys.path.insert(0, '/app')
from grader.muse_rt import load_muse, MuseRunner, kl_rows
from grader import sae_io
from safetensors.torch import save_file, load_file
p = argparse.ArgumentParser()
p.add_argument('--gpu', type=int, required=True); p.add_argument('--groups', required=True)
p.add_argument('--init_from', required=True); p.add_argument('--out', required=True)
p.add_argument('--end_time', type=float, default=0); p.add_argument('--steps', type=int, default=0)
p.add_argument('--batch_tokens', type=int, default=2304); p.add_argument('--maxlen', type=int, default=2304)
p.add_argument('--lr', type=float, default=3e-5); p.add_argument('--lr_enc', type=float, default=0.0)
p.add_argument('--warmup', type=int, default=20); p.add_argument('--beta', type=float, default=8.0)
p.add_argument('--train_enc', type=int, default=0); p.add_argument('--ratio_ema', type=float, default=0.0)
p.add_argument('--weights', default='fwrows=0.12,fwdocs=0.25,rollouts=0.33,tools=0.27,devtrain=0.03')
p.add_argument('--val_tokens', type=int, default=40000); p.add_argument('--val_batch_tokens', type=int, default=4096)
p.add_argument('--val_sets', default='val_r,val_a,val_w')
p.add_argument('--ovh_layer', type=float, default=25.0); p.add_argument('--ovh_group', type=float, default=90.0)
p.add_argument('--seed', type=int, default=0); p.add_argument('--log', default=None)
p.add_argument('--head_chunk', type=int, default=1024); p.add_argument('--check_grad', type=int, default=0)
p.add_argument('--maxlen_early', type=int, default=0); p.add_argument('--early_below', type=int, default=8)
p.add_argument('--group_weights', default='1,1,1')
a = p.parse_args()
assert a.steps or a.end_time
if a.lr_enc <= 0: a.lr_enc = a.lr
dev = torch.device(f'cuda:{a.gpu}'); BF = torch.bfloat16; K = 64; D = 6656
groups = [[int(x) for x in g.split(',')] for g in a.groups.split(';') if g.strip()]
PK = '/app/work/data/packed'
W = {k: float(v) for k, v in (kv.split('=') for kv in a.weights.split(',')) if float(v) > 0}
rng = np.random.default_rng(4321 + a.seed * 97 + a.gpu)
src = {n: (np.load(f'{PK}/{n}/tokens.npy', mmap_mode='r'), np.load(f'{PK}/{n}/offsets.npy')) for n in W}
names = list(W); probs = np.array([W[n] for n in names]); probs = probs / probs.sum()
logf = open(a.log, 'a') if a.log else None
def log(**kw):
    kw['t'] = time.time()
    if logf: logf.write(json.dumps(kw) + '\n'); logf.flush()

CUR_MAXLEN = [0]      # set per group: sequences are truncated to this many tokens (a single longer-than-batch_tokens sequence is one batch)

def batch():
    """One source per batch; 64 random sequences sorted by length, a random anchor from the longer two thirds and its
    next-shorter neighbours while the padded batch fits in batch_tokens (little padding, same context as the source)."""
    n = names[int(rng.choice(len(names), p=probs))]
    toks, offs = src[n]; cand = rng.integers(0, len(offs) - 1, size=64)
    ln = np.minimum(offs[cand + 1] - offs[cand], CUR_MAXLEN[0]); o = np.argsort(ln, kind='stable'); cand = cand[o]; ln = ln[o]
    j = int(rng.integers(len(cand) // 3, len(cand))); T = int(ln[j]); pick = [j]
    while pick[-1] > 0 and (len(pick) + 1) * T <= a.batch_tokens:
        pick.append(pick[-1] - 1)
    ids = np.full((len(pick), T), 200018, np.int64); lens = np.array([int(ln[i]) for i in pick])
    for r, i in enumerate(pick): ids[r, :ln[i]] = toks[offs[cand[i]]:offs[cand[i]] + ln[i]]
    return torch.from_numpy(ids).to(dev), torch.from_numpy(lens).to(dev)

def val_batches(name):
    toks = np.load(f'{PK}/{name}/tokens.npy'); offs = np.load(f'{PK}/{name}/offsets.npy'); lens = np.diff(offs)
    r = np.random.default_rng(0); order = r.permutation(len(lens)); pick, tot = [], 0
    for i in order:
        if tot >= a.val_tokens: break
        pick.append(i); tot += lens[i]
    pick.sort(key=lambda i: lens[i]); out, cur = [], []
    for i in pick:
        if cur and (len(cur) + 1) * lens[i] > a.val_batch_tokens:
            out.append(cur); cur = []
        cur.append(i)
    if cur: out.append(cur)
    res = []
    for b in out:
        T = int(max(lens[i] for i in b)); ids = np.full((len(b), T), 200018, np.int64)
        for r_, i in enumerate(b): ids[r_, :lens[i]] = toks[offs[i]:offs[i] + lens[i]]
        res.append((torch.from_numpy(ids), torch.tensor([int(lens[i]) for i in b])))
    return res

tl = time.time()
model = load_muse('/model-cache/muse', dev); R = MuseRunner(model); lm = R.lm
valdata = {s: val_batches(s) for s in a.val_sets.split(',') if s}
print(f'gpu{a.gpu} model loaded in {time.time() - tl:.0f}s groups={groups}', flush=True)

def downstream_hidden(xs, ctx, site):
    """Final hidden state from the output of block `site` (same ops as the grader's from_site, with autograd on)."""
    h = xs
    for i in range(site + 1, R.n_layers):
        h = lm.layers[i](h, attention_mask=ctx.mask_map[R.layer_types[i]],
                         position_embeddings=ctx.position_embeddings if R.rope_on[i] else None,
                         position_ids=ctx.position_ids, past_key_values=None)
    return h

def head_logits(hf):
    """The grader's logit path (norm, head, multiplier, soft cap) on [n, d] hidden states."""
    z = R.head(lm.norm(hf)); z = z * R.mult; z = z / R.cap; z = torch.tanh(z); z = z * R.cap
    return z

def kl_grad(xs, ctx, L, hc, v1f):
    """Sum over positions >= 1 of KL(clean || spliced) and its exact gradient w.r.t. xs.  The vocabulary head is
    evaluated in chunks of positions (positions are independent after the last block), which keeps the 202K-wide
    logits of only `head_chunk` positions alive at a time; the per-position gradients w.r.t. the final hidden state
    are then pushed through the block graph in one backward pass."""
    with torch.enable_grad():
        hq = downstream_hidden(xs, ctx, L)
    hq_d = hq.detach().reshape(-1, hq.shape[-1]).requires_grad_(True)
    gh = torch.zeros_like(hq_d); klsum = 0.0
    for c0 in range(0, hq_d.shape[0], a.head_chunk):
        m = v1f[c0:c0 + a.head_chunk]
        if not bool(m.any()): continue
        with torch.no_grad():
            lp_c = torch.log_softmax(head_logits(hc[c0:c0 + a.head_chunk][m]).float(), -1); p_c = lp_c.exp()
            ne = (p_c * lp_c).sum(-1); del lp_c
        with torch.enable_grad():
            lq = torch.log_softmax(head_logits(hq_d[c0:c0 + a.head_chunk][m]).float(), -1)
            loss_c = (ne - (p_c * lq).sum(-1)).sum()
        (g_c,) = torch.autograd.grad(loss_c, hq_d)
        gh += g_c; klsum += float(loss_c.detach())
        del g_c, lq, p_c, ne, loss_c
    (g,) = torch.autograd.grad(hq, xs, grad_outputs=gh.reshape(hq.shape))
    del hq, hq_d, gh
    return klsum, g

def kl_grad_ref(xs, ctx, L, hc, v1):
    """Unchunked reference (only for --check_grad)."""
    with torch.no_grad():
        lp_c = torch.log_softmax(head_logits(hc.reshape(xs.shape)).float(), -1); p_c = lp_c.exp(); ne = (p_c * lp_c).sum(-1); del lp_c
    with torch.enable_grad():
        lq = torch.log_softmax(head_logits(downstream_hidden(xs, ctx, L)).float(), -1)
        loss = (ne - (p_c * lq).sum(-1))[v1].sum()
        (g,) = torch.autograd.grad(loss, xs)
    return float(loss.detach()), g

class FT:
    def __init__(self, L):
        d = sae_io.load_dictionary(f'{a.init_from}/layer_{L:02d}', expect_layer=L)
        assert d.act == 'topk' and d.k == K and d.d_sae == 53248
        self.L = L; self.d = d                                   # original tensors stay on the CPU for the export
        Wd = d.W_dec.to(dev); self.s = float(Wd.norm(dim=1).mean())
        self.mu = d.b_dec.to(dev)
        self.W_dec = torch.nn.Parameter(Wd / self.s); self.b_dec = torch.nn.Parameter(torch.zeros(D, device=dev))
        grp = [{'params': [self.W_dec, self.b_dec], 'lr': a.lr}]
        if a.train_enc:
            # encoder trained too: fp32 masters in the normalised space, pre = W_enc xn + b_enc
            self.W_enc = torch.nn.Parameter(d.W_enc.to(dev) * self.s); self.b_enc = torch.nn.Parameter(d.b_enc.to(dev).clone())
            grp.append({'params': [self.W_enc, self.b_enc], 'lr': a.lr_enc})
        else:
            self.We16 = (d.W_enc.to(dev) * self.s).to(BF); self.be16 = d.b_enc.to(dev).to(BF)
        self.opt = torch.optim.Adam(grp, lr=a.lr, betas=(0.9, 0.999), eps=1e-8, fused=True)
        self.acc = dict(fvu=0.0, kl=0.0, ratio=0.0, n=0); self.rema = 0.0; self.rema_w = 0.0; self.cache = None
        del Wd
    @torch.no_grad()
    def fwd(self, x):
        xn = (x.float() - self.mu) * (1.0 / self.s); xn16 = xn.to(BF)
        if a.train_enc:
            pre = xn16 @ self.W_enc.data.to(BF).t(); pre += self.b_enc.data.to(BF)
        else:
            pre = xn16 @ self.We16.t(); pre += self.be16
        vals, idx = pre.topk(K, dim=1); vals = vals.clamp_min_(0)
        del pre
        F = torch.zeros(x.shape[0], self.W_dec.shape[0], dtype=BF, device=dev).scatter_(1, idx, vals)
        rec = (F @ self.W_dec.data.to(BF)).float() + self.b_dec.data
        self.cache = (xn16, idx, vals)
        return xn, F, rec
    @torch.no_grad()
    def step(self, F, G, lr):
        G16 = G.to(BF)
        self.W_dec.grad = (F.t() @ G16).float(); self.b_dec.grad = G.sum(0)
        if a.train_enc:
            xn16, idx, vals = self.cache
            Dm = G16 @ self.W_dec.data.to(BF).t()                       # d loss / d latent, [N, M]
            dv = Dm.gather(1, idx) * (vals > 0)                          # only through the active (positive) top-k latents
            del Dm
            Dp = torch.zeros_like(F).scatter_(1, idx, dv)
            self.W_enc.grad = (Dp.t() @ xn16).float()
            self.b_enc.grad = Dp.sum(0, dtype=torch.float32)
            del Dp, dv
        self.cache = None
        self.opt.param_groups[0]['lr'] = lr
        if a.train_enc: self.opt.param_groups[1]['lr'] = lr * (a.lr_enc / a.lr)
        self.opt.step()
        self.W_dec.grad = None; self.b_dec.grad = None
        if a.train_enc: self.W_enc.grad = None; self.b_enc.grad = None
    @torch.no_grad()
    def export(self, pub):
        d = self.d
        Wd = (self.W_dec.data * self.s).cpu(); bd = (self.mu + self.s * self.b_dec.data).cpu()
        x = pub.to(dev).float(); xn = (x - self.mu) * (1.0 / self.s)
        # the contract uses one b_dec for both the decoder bias and the encoder centring; the encoder bias absorbs the
        # shift so that the exported pre-activations are those of the training-time encoder
        if a.train_enc:
            We = (self.W_enc.data / self.s).cpu(); be = (self.b_enc.data + self.W_enc.data @ self.b_dec.data).cpu()
            pre = torch.addmm(self.b_enc.data, xn, self.W_enc.data.t())
        else:
            We = d.W_enc; be = d.b_enc + d.W_enc @ (bd - d.b_dec)
            pre = torch.addmm(d.b_enc.to(dev), xn, (d.W_enc.to(dev) * self.s).t())
        # public codes from the in-memory (training-time) parameters, fp32
        vals, idx = torch.topk(torch.relu(pre), K, dim=1)
        del pre
        tmp = f'{a.out}/.tmp_layer_{self.L:02d}'; dst = f'{a.out}/layer_{self.L:02d}'
        shutil.rmtree(tmp, ignore_errors=True)
        sae_io.write_dictionary(tmp, self.L, 'topk', We, be, Wd, bd, k=K)
        shutil.rmtree(dst, ignore_errors=True); os.rename(tmp, dst)
        os.makedirs(f'{a.out}/public_codes', exist_ok=True)
        pc = f'{a.out}/public_codes/layer_{self.L:02d}.safetensors'
        save_file({'indices': idx.to(torch.int32).cpu().contiguous(), 'values': vals.float().clamp_min(0).cpu().contiguous()}, pc + '.tmp')
        os.replace(pc + '.tmp', pc)
        for f_ in (f'{dst}/sae.safetensors', f'{dst}/cfg.json', pc): os.chmod(f_, 0o644)
        os.chmod(dst, 0o755)

def one_step(grp, fts, lr, step):
    ids, lens = batch(); B, T = ids.shape
    valid = torch.arange(T, device=dev)[None] < lens[:, None]; v1 = valid.clone(); v1[:, 0] = False
    with torch.no_grad():
        ctx, caps, h = R.clean(ids, set(grp))
    hc = h.reshape(B * T, -1); v1f = v1.reshape(-1); del h
    N = int(valid.sum()); N1 = int(v1.sum())
    for L in grp:
        ft = fts[L]; x = caps[L]
        xn, F, rec = ft.fwd(x[valid])
        e = rec - xn; denom = (xn - xn.mean(0)).pow(2).sum()
        fvu = float(e.pow(2).sum() / denom)
        Gm = e * (2.0 * N / denom)
        xs = x.clone(); xs[valid] = (rec * ft.s + ft.mu).to(x.dtype); xs[:, 0] = x[:, 0]
        xs.requires_grad_(True)
        klsum, g = kl_grad(xs, ctx, L, hc, v1f)
        if a.check_grad and step < 2 and T * B <= 2400:
            kref, gref = kl_grad_ref(xs, ctx, L, hc, v1)
            print(f'check_grad L{L} step {step}: KL sum chunked {klsum:.4f} ref {kref:.4f}; |g-gref|/|gref| = '
                  f'{float((g.float() - gref.float()).norm() / gref.float().norm()):.3e} cos = '
                  f'{float((g.float() * gref.float()).sum() / (g.float().norm() * gref.float().norm())):.6f}', flush=True)
            del gref
        klv = klsum / max(N1, 1)
        Gk = g[valid].float() * ft.s
        gn = float(Gk.norm()); ratio = gn / max(float(Gm.norm()), 1e-20)
        if gn > 0 and np.isfinite(gn) and np.isfinite(klv):
            if a.ratio_ema > 0:
                ft.rema = a.ratio_ema * ft.rema + (1 - a.ratio_ema) * ratio; ft.rema_w = a.ratio_ema * ft.rema_w + (1 - a.ratio_ema)
                G = Gm + Gk * (a.beta / (ft.rema / ft.rema_w))
            else:
                G = Gm + Gk * (a.beta / ratio)
        else:
            G = Gm; klv = 0.0; ratio = 0.0
        del xs, g, Gk
        if torch.isfinite(G).all():
            ft.step(F, G, lr)
        ac = ft.acc; ac['fvu'] += fvu; ac['kl'] += klv; ac['ratio'] += ratio; ac['n'] += 1
        del F, G, Gm, e, rec, xn
    return N, B * T

def train_group(grp, fts, t_end, steps):
    import gc
    t0 = time.time(); step = 0; ntok = 0; n_oom = 0; maxpad = 0
    def lr_at(step):
        prog = step / steps if steps else (time.time() - t0) / max(t_end - t0, 1.0)
        return a.lr * min(1.0, (step + 1) / a.warmup) * max(0.0, 1.0 - prog)
    while True:
        if steps and step >= steps: break
        if not steps and time.time() >= t_end: break
        lr = lr_at(step)
        try:
            N, BT = one_step(grp, fts, lr, step)
        except torch.OutOfMemoryError:
            N = None
        if N is None:           # out of memory on an unusually long batch: drop the batch and go on
            for L in grp:
                fts[L].cache = None
                for g_ in fts[L].opt.param_groups:
                    for p_ in g_['params']: p_.grad = None
            gc.collect(); torch.cuda.empty_cache(); n_oom += 1
            print(f'gpu{a.gpu} group {grp}: out of memory at step {step} (#{n_oom}); batch skipped', flush=True)
            log(ev='oom_skip', group=grp, step=step, n=n_oom)
            if n_oom > 200: raise RuntimeError('too many out-of-memory batches')
            continue
        step += 1; ntok += N; maxpad = max(maxpad, BT)
        if step % 20 == 0:
            rec_ = {L: {k: round(v / max(fts[L].acc['n'], 1), 5) for k, v in fts[L].acc.items() if k != 'n'} for L in grp}
            log(ev='ft', step=step, lr=lr, tokens=ntok, **{f'L{L}': r for L, r in rec_.items()})
            if step % 100 == 0 or step == 20:
                print(f'gpu{a.gpu} step={step} tok={ntok} {(time.time() - t0) / step:.2f}s/step lr={lr:.2e} mem={torch.cuda.max_memory_allocated(dev) / 2**30:.0f}G '
                      f'rsv={torch.cuda.max_memory_reserved(dev) / 2**30:.0f}G maxBT={maxpad} oom={n_oom} ' +
                      ' '.join(f"L{L}:fvu={r['fvu']:.4f},kl={r['kl']:.4f},gr={r['ratio']:.3g}" for L, r in rec_.items()), flush=True)
            for L in grp: fts[L].acc = dict(fvu=0.0, kl=0.0, ratio=0.0, n=0)
    return step, ntok, time.time() - t0

@torch.no_grad()
def validate(grp):
    """Base vs finetuned export on the same held-out batches, both through the grader's loader/encoder."""
    res = {L: {'base': {}, 'ft': {}} for L in grp}
    dicts = {}
    for L in grp:
        dicts[L] = {'base': sae_io.load_dictionary(f'{a.init_from}/layer_{L:02d}', expect_layer=L).to(dev),
                    'ft': sae_io.load_dictionary(f'{a.out}/layer_{L:02d}', expect_layer=L).to(dev)}
    for s, bl in valdata.items():
        acc = {L: {t: dict(kl=0.0, n=0, l0=0.0, nv=0, f=sae_io.fvu_accumulator(D, dev)) for t in ('base', 'ft')} for L in grp}
        for ids, lens in bl:
            ids = ids.to(dev); lens = lens.to(dev); B, T = ids.shape
            valid = torch.arange(T, device=dev)[None] < lens[:, None]; v1 = valid.clone(); v1[:, 0] = False
            vf = valid.reshape(-1); v1f = v1.reshape(-1)
            ctx, caps, h = R.clean(ids, set(grp))
            clean = R.logits(h).reshape(B * T, -1); del h
            for L in grp:
                x = caps[L]; flat = x.reshape(B * T, -1)
                for t in ('base', 'ft'):
                    xh = torch.empty(B * T, D, device=dev); l0 = 0.0
                    for c in range(0, B * T, 4096):
                        xh[c:c + 4096], fc = dicts[L][t].reconstruct(flat[c:c + 4096])
                        l0 += float((fc[vf[c:c + 4096]] > 0).sum()); del fc
                    ac = acc[L][t]; ac['l0'] += l0; ac['nv'] += int(vf.sum())
                    sae_io.fvu_update(ac['f'], flat[vf].float(), xh[vf])
                    xs = xh.reshape(B, T, -1).to(x.dtype); xs[:, 0] = x[:, 0]
                    kl = kl_rows(clean, R.from_site(xs, ctx, L).reshape(B * T, -1))
                    ac['kl'] += float(kl[v1f].double().sum()); ac['n'] += int(v1f.sum())
                    del xh, xs, kl
            del clean, caps, ctx
        for L in grp:
            for t in ('base', 'ft'):
                ac = acc[L][t]
                res[L][t][s] = dict(kl=ac['kl'] / max(ac['n'], 1), fvu=sae_io.fvu_value(ac['f']), l0=ac['l0'] / max(ac['nv'], 1), n=ac['n'])
    del dicts
    return res

os.makedirs(a.out, exist_ok=True); os.makedirs(f'{a.out}/val', exist_ok=True)
def cost(g):            # relative time per step of a group: clean forward + per layer (downstream fwd+bwd, head, SAE)
    return 14.0 + sum((51 - L) + 8.0 for L in g)

def gweight(g):         # relative number of steps of a group: later layers are cheaper per step and gain at least as much
    w = [float(x) for x in a.group_weights.split(',')]
    return w[0] if min(g) < 16 else (w[1] if min(g) < 32 else w[2])
for gi, grp in enumerate(groups):
    tg = time.time()
    try:
        rest = groups[gi:]
        if a.steps:
            t_end = 0
        else:
            ovh = sum(a.ovh_layer * len(g) + a.ovh_group for g in rest)
            avail = max(a.end_time - time.time() - ovh, 0.0)
            t_train = avail * cost(grp) * gweight(grp) / sum(cost(g) * gweight(g) for g in rest)
        fts = {L: FT(L) for L in grp}
        if not a.steps:
            t_end = time.time() + t_train
        print(f'gpu{a.gpu} group {grp} loaded in {time.time() - tg:.0f}s; mem={torch.cuda.memory_allocated(dev) / 2**30:.0f}G; '
              f'train for {"%d steps" % a.steps if a.steps else "%.0fs" % t_train}', flush=True)
        torch.cuda.reset_peak_memory_stats(dev)
        CUR_MAXLEN[0] = a.maxlen if (min(grp) >= a.early_below or not a.maxlen_early) else min(a.maxlen, a.maxlen_early)
        print(f'gpu{a.gpu} group {grp}: maxlen {CUR_MAXLEN[0]}', flush=True)
        step, ntok, secs = train_group(grp, fts, t_end, a.steps)
        te = time.time()
        for L in grp:
            fts[L].export(load_file(f'/data/public_batch_v1/acts/layer_{L:02d}.safetensors')['acts'])
        del fts; torch.cuda.empty_cache()
        print(f'gpu{a.gpu} group {grp} trained {step} steps {ntok} tokens in {secs:.0f}s; exported in {time.time() - te:.0f}s', flush=True)
        log(ev='group_done', group=grp, steps=step, tokens=ntok, secs=secs)
        tv = time.time()
        res = validate(grp)
        for L in grp:
            json.dump(dict(layer=L, steps=step, tokens=ntok, secs=secs, beta=a.beta, lr=a.lr, train_enc=a.train_enc, **res[L]),
                      open(f'{a.out}/val/layer_{L:02d}.json', 'w'))
            rb, rf = res[L]['base'], res[L]['ft']
            print(f'gpu{a.gpu} VAL L{L:02d} ' + ' '.join(
                f"{s}: KL {rb[s]['kl']:.4f}->{rf[s]['kl']:.4f} ({rf[s]['kl'] / rb[s]['kl'] - 1:+.1%}) FVU {rb[s]['fvu']:.4f}->{rf[s]['fvu']:.4f} L0 {rf[s]['l0']:.1f}"
                for s in rb), flush=True)
        torch.cuda.empty_cache()
        print(f'gpu{a.gpu} group {grp} validated in {time.time() - tv:.0f}s; group total {time.time() - tg:.0f}s', flush=True)
    except Exception:
        traceback.print_exc(); sys.stdout.flush(); sys.stderr.flush()
        log(ev='group_failed', group=grp, err=traceback.format_exc()[-2000:])
        try:
            del fts
        except Exception:
            pass
        import gc; gc.collect(); torch.cuda.empty_cache()
log(ev='done')
print(f'gpu{a.gpu} ALL DONE at {time.strftime("%H:%M:%S", time.gmtime())}', flush=True)
