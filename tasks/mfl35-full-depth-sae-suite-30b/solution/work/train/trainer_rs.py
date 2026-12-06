#!/usr/bin/env python3
"""Pipelined multi-GPU trainer: one TopK dictionary per residual site of Muse, all sites trained from one forward stream.

Muse's decoder layers are spread over the GPUs in order; each GPU runs its layers and, right after each layer, trains
that layer's dictionary on the fresh activations (through a per-dictionary shuffle buffer), then hands the residual
stream to the next GPU.  Dictionaries are TopK (k = 64, 53,248 latents) trained in a normalised input space
x_n = (x - mu) / s and exported with the normalisation folded into the weights (contract format, fp32).
"""
import os, sys, json, time, math, threading, queue, argparse, shutil, traceback
import numpy as np, torch
sys.path.insert(0, '/app')
from grader.muse_rt import load_muse, MuseRunner
from grader import sae_io
from safetensors.torch import save_file, load_file

BF = torch.bfloat16
PAD = 200018
D = 6656

p = argparse.ArgumentParser()
p.add_argument('--gpus', default='0,1,2,3,4,5,6,7')
p.add_argument('--split', default='7,7,7,7,7,7,7,3')
p.add_argument('--saes', default='all', help="'all' or e.g. '13;26:lr=2e-4;26:lr=4e-4' (layer[:hp=value,...])")
p.add_argument('--M', type=int, default=53248)
p.add_argument('--k', type=int, default=64)
p.add_argument('--buf', type=int, default=262144)
p.add_argument('--nb', type=int, default=16384, help='tokens per dictionary step')
p.add_argument('--batch_tokens', type=int, default=16384, help='padded tokens per model batch')
p.add_argument('--lr', type=float, default=1.5e-4)
p.add_argument('--warmup', type=int, default=500)
p.add_argument('--lr_floor', type=float, default=0.05)
p.add_argument('--decay_from', type=float, default=0.5)
p.add_argument('--aux_alpha', type=float, default=1 / 32)
p.add_argument('--k_aux', type=int, default=512)
p.add_argument('--dead_steps', type=int, default=400)
p.add_argument('--aux_max', type=int, default=4096)
p.add_argument('--dead_freq', type=float, default=0.0, help='>0: a latent is in the AuxK set while its firing frequency over the last dead_steps/2..dead_steps steps is below this')
p.add_argument('--stat_every', type=int, default=500)
p.add_argument('--end_time', type=float, required=True)
p.add_argument('--out', default='/app/submission')
p.add_argument('--work', default='/app/work/run')
p.add_argument('--export_every', type=float, default=5400)
p.add_argument('--first_export', type=float, default=2400)
p.add_argument('--eval_every', type=float, default=2400)
p.add_argument('--weights', default='fwrows=0.25,fwdocs=0.15,rollouts=0.35,tools=0.22,devtrain=0.03')
p.add_argument('--selftest', action='store_true')
p.add_argument('--no_export', action='store_true')
p.add_argument('--seed', type=int, default=0)
p.add_argument('--init_from', default=None)
p.add_argument('--resample', type=float, default=0.0, help='with --init_from: re-initialise latents that never fire on the calibration buffer and have no positive pre-activation there; value = encoder norm of the new rows relative to the mean encoder norm of live rows')
p.add_argument('--resample_cos', type=float, default=0.5, help='max cosine between two resampled directions')
p.add_argument('--resample_caps', default='', help='JSON file {layer: max number of latents to resample}; layers not listed are not capped')
p.add_argument('--resample_pre', type=float, default=0.0, help='a silent latent is resampled if its max pre-activation on the buffer is <= this fraction of the mean TopK threshold')
p.add_argument('--fw', type=float, default=0.0, help='weight of the output-sensitivity (Fisher) metric in the loss')
p.add_argument('--fwl', type=float, default=0.0, help='Fisher-weighted loss e^T A2 e in the plain parameterisation (finetune)')
p.add_argument('--fcap', type=float, default=0.0, help='cap on the eigenvalues of M/q used by --fwl (0 = none)')
p.add_argument('--fisher_dir', default='/app/work/fisher')
p.add_argument('--stop_layer', type=int, default=51, help='pilots only: do not run the model beyond this layer')
p.add_argument('--sched_steps', type=int, default=0, help='baseline emulation: step-based warmup + linear decay to 0, stop after N steps')
args = p.parse_args()

os.makedirs(args.work, exist_ok=True)
LOG = open(f'{args.work}/log.jsonl', 'a')
LOCK = threading.Lock()
def log(**kw):
    kw['t'] = round(time.time(), 1)
    with LOCK:
        LOG.write(json.dumps(kw) + '\n'); LOG.flush()
def say(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)

CTL = {'end_time': args.end_time, 'lr_scale': 1.0}
T0 = time.time()

# ------------------------------------------------------------------------------------------------ data
PK = '/app/work/data/packed'
def load_packed(name):
    return np.load(f'{PK}/{name}/tokens.npy', mmap_mode='r'), np.load(f'{PK}/{name}/offsets.npy')

def ensure_fwrows():
    if not os.path.exists(f'{PK}/fwrows/tokens.npy'):
        import datasets
        ds = datasets.load_from_disk('/data/start_data_v1/sparsify_train')
        col = ds.data.column('input_ids')
        parts = [c.values.to_numpy(zero_copy_only=False).astype(np.int32) for c in col.chunks]
        toks = np.concatenate(parts)
        assert toks.size == len(ds) * 2048, (toks.size, len(ds))
        os.makedirs(f'{PK}/fwrows', exist_ok=True)
        np.save(f'{PK}/fwrows/tokens.npy', toks)
        np.save(f'{PK}/fwrows/offsets.npy', np.arange(len(ds) + 1, dtype=np.int64) * 2048)

class Source:
    def __init__(self, name, seed):
        self.name = name
        self.toks, self.offs = load_packed(name)
        self.lens = np.diff(self.offs)
        self.rng = np.random.default_rng(seed)
        self.q = []; self.epoch = 0; self.tok_served = 0
    def pack(self, order):
        out, cur, curmax = [], [], 0
        for i in order:
            L = int(self.lens[i]); Tp = -(-max(curmax, L) // 64) * 64
            if cur and (len(cur) + 1) * Tp > args.batch_tokens:
                out.append(cur); cur, curmax = [], 0
            cur.append(int(i)); curmax = max(curmax, L)
        if cur:
            out.append(cur)
        return out
    def refill(self):
        key = self.lens + self.rng.integers(0, 48, len(self.lens))
        b = self.pack(np.argsort(key, kind='stable'))
        self.rng.shuffle(b)
        self.q = b; self.epoch += 1
    def make(self, idxs):
        T = -(-max(int(self.lens[i]) for i in idxs) // 64) * 64
        ids = np.full((len(idxs), T), PAD, np.int64); lens = np.zeros(len(idxs), np.int64)
        for r, i in enumerate(idxs):
            L = int(self.lens[i]); ids[r, :L] = self.toks[self.offs[i]:self.offs[i] + L]; lens[r] = L
        return ids, lens
    def next(self):
        if not self.q:
            self.refill()
        ids, lens = self.make(self.q.pop())
        self.tok_served += int(lens.sum())
        return ids, lens

# ------------------------------------------------------------------------------------------------ model
gpus = [int(x) for x in args.gpus.split(',')]
split = [int(x) for x in args.split.split(',')]
assert len(gpus) == len(split) and sum(split) == 52
devs = [torch.device(f'cuda:{g}') for g in gpus]
G = len(devs)
stage_layers, a = [], 0
for n in split:
    stage_layers.append(list(range(a, a + n))); a += n
layer_dev = {i: devs[g] for g in range(G) for i in stage_layers[g]}

say('loading Muse on', devs[0])
model = load_muse('/model-cache/muse', devs[0])
R = MuseRunner(model)
lm = R.lm
for i in range(52):
    if i > args.stop_layer:
        lm.layers[i] = torch.nn.Identity()       # pilots: layers beyond the last trained site are not needed
    else:
        lm.layers[i].to(layer_dev[i])
model.lm_head.to('cpu'); lm.norm.to('cpu')      # not needed for training
torch.cuda.empty_cache()
layer_types, rope_on = R.layer_types, R.rope_on
say('model ready', round(time.time() - T0, 1), 's')

def mv(o, dev):
    if o is None:
        return None
    if torch.is_tensor(o):
        return o.to(dev)
    if isinstance(o, dict):
        return {k: mv(v, dev) for k, v in o.items()}
    if isinstance(o, (tuple, list)):
        return type(o)(mv(v, dev) for v in o)
    return o.to(dev) if hasattr(o, 'to') else o

# ------------------------------------------------------------------------------------------------ dictionaries
M, K, NB = args.M, args.k, args.nb
TRAIN_T0 = [None]

def lr_now(step, hp):
    if args.sched_steps:
        N = args.sched_steps
        f = step / args.warmup if step < args.warmup else max(0.0, (N - step) / max(1, N - args.warmup))
        return hp['lr'] * f
    t0 = TRAIN_T0[0]; end = CTL['end_time']
    prog = min(max((time.time() - t0) / max(end - t0, 1.0), 0.0), 1.0)
    df = args.decay_from
    dec = 1.0 if prog < df else args.lr_floor + (1 - args.lr_floor) * (1 - (prog - df) / (1 - df))
    return hp['lr'] * CTL['lr_scale'] * min(1.0, step / args.warmup) * dec

WRITEQ = queue.Queue()
def writer():
    while True:
        job = WRITEQ.get()
        if job is None:
            break
        try:
            job()
        except Exception:
            traceback.print_exc()
        WRITEQ.task_done()

class SAE:
    def __init__(self, layer, dev, hp, name, primary):
        self.L, self.dev, self.hp, self.name, self.primary = layer, dev, hp, name, primary
        self.buf = torch.empty(args.buf, D, dtype=BF, device=dev)
        self.fill = 0; self.ready = False; self.step_n = 0
        self.carry = None
        self.loss_acc = torch.zeros((), device=dev); self.aux_acc = torch.zeros((), device=dev); self.loss_cnt = 0
        self.loss_last = float('nan'); self.aux_last = 0.0; self.n_dead = 0
        self.ev = {}
        self.pub = load_file(f'/data/public_batch_v1/acts/layer_{layer:02d}.safetensors')['acts']

    # ---- init
    def calibrate_and_init(self):
        dev = self.dev
        sx = torch.zeros(D, dtype=torch.float64, device=dev); sxx = torch.zeros((), dtype=torch.float64, device=dev)
        for c in range(0, self.fill, 32768):
            xb = self.buf[c:c + 32768].double(); sx += xb.sum(0); sxx += (xb * xb).sum()
        mu = sx / self.fill
        var = sxx / self.fill - (mu * mu).sum()
        self.mu = mu.float(); self.s = float(var.sqrt())
        self.A = self.A16 = self.Ainv = None; self.q = None
        fw = self.hp.get('fw', args.fw)
        if fw > 0:
            # loss metric A^2 = (1 - fw) I + fw M / q, with q chosen so that the M-weighted variance of the calibration
            # data equals its plain variance; the dictionary is trained on z = A (x - mu) / s
            Mf = torch.load(f'{args.fisher_dir}/M_{self.L:02d}.pt').to(dev).double()
            Mf = (Mf + Mf.t()) / 2
            num = torch.zeros((), dtype=torch.float64, device=dev); den = torch.zeros((), dtype=torch.float64, device=dev)
            for c in range(0, min(self.fill, 131072), 16384):
                xc = (self.buf[c:c + 16384].double() - mu) / self.s
                num += ((xc @ Mf) * xc).sum(); den += (xc * xc).sum()
            q = num / den
            self.q = float(q)
            A2 = fw * Mf / q
            A2.diagonal().add_(1 - fw)
            ev, V = torch.linalg.eigh(A2)
            ev = ev.clamp_min(1e-4)
            self.A = ((V * ev.sqrt()) @ V.t()).float(); self.Ainv = ((V / ev.sqrt()) @ V.t()).float()
            self.A16 = self.A.to(BF)
            log(ev='metric', sae=self.name, fw=fw, q=float(q), ev_max=float(ev.max()), ev_min=float(ev.min()),
                ev_top=[float(v) for v in ev[-5:]])
            del Mf, A2, V
        g = torch.Generator(device=dev); g.manual_seed(self.hp.get('seed', args.seed) * 1000 + self.L)
        W = torch.randn(M, D, generator=g, device=dev)
        W /= W.norm(dim=1, keepdim=True)
        b_enc = torch.zeros(M, device=dev); b_dec = torch.zeros(D, device=dev); We = W.clone()
        if args.init_from:
            d = sae_io.load_dictionary(f'{args.init_from}/layer_{self.L:02d}', expect_layer=self.L)
            Wd = d.W_dec.to(dev); s_old = float(Wd.norm(dim=1).mean())
            W = Wd / Wd.norm(dim=1, keepdim=True); We = d.W_enc.to(dev) * s_old; b_enc = d.b_enc.to(dev)
            self.mu = d.b_dec.to(dev); self.s = s_old
            rs = self.hp.get('resample', args.resample)
            if rs > 0:
                self.resample_dead(W, We, b_enc, rs)
        self.A2 = None
        fwl = self.hp.get('fwl', args.fwl)
        if fwl > 0:
            # weighted loss e^T A2 e with A2 = (1 - fwl) I + fwl M / q in the plain parameterisation (nothing to fold
            # at export); q makes the M-weighted variance of the buffer equal to its plain variance
            Mf = torch.load(f'{args.fisher_dir}/M_{self.L:02d}.pt').to(dev).double()
            Mf = (Mf + Mf.t()) / 2
            num = torch.zeros((), dtype=torch.float64, device=dev); den = torch.zeros((), dtype=torch.float64, device=dev)
            mu64 = self.mu.double()
            for c in range(0, min(self.fill, 131072), 16384):
                xc = (self.buf[c:c + 16384].double() - mu64) / self.s
                xc = xc - xc.mean(0)
                num += ((xc @ Mf) * xc).sum(); den += (xc * xc).sum()
            q = float(num / den)
            Mq = Mf / q
            fcap = self.hp.get('fcap', args.fcap)
            if fcap > 0:
                ev, V = torch.linalg.eigh(Mq)
                ev = ev.clamp(0, fcap)
                Mq = (V * ev) @ V.t()
                # renormalise after the cap so that the weighted variance again equals the plain variance
                num = torch.zeros((), dtype=torch.float64, device=dev)
                for c in range(0, min(self.fill, 131072), 16384):
                    xc = (self.buf[c:c + 16384].double() - mu64) / self.s
                    xc = xc - xc.mean(0)
                    num += ((xc @ Mq) * xc).sum()
                Mq = Mq * float(den / num)
                del V
            A2 = fwl * Mq
            A2.diagonal().add_(1 - fwl)
            self.A2 = A2.float()
            log(ev='metric_fwl', sae=self.name, fwl=fwl, q=q, fcap=fcap, diag_mean=float(A2.diagonal().mean()), diag_max=float(A2.diagonal().max()))
            del Mf, Mq, A2
        P = torch.nn.Parameter
        self.W_enc, self.b_enc, self.W_dec, self.b_dec = P(We), P(b_enc), P(W), P(b_dec)
        self.opt = torch.optim.Adam([self.W_enc, self.b_enc, self.W_dec, self.b_dec], lr=self.hp['lr'],
                                    betas=(0.9, 0.999), eps=1e-8, fused=True)
        self.last_fired = torch.zeros(M, dtype=torch.long, device=dev)
        self.fire_cnt = torch.zeros(M, dtype=torch.long, device=dev); self.fire_tok = 0
        self.cnt_cur = torch.zeros(M, dtype=torch.long, device=dev); self.cnt_prev = torch.zeros(M, dtype=torch.long, device=dev)
        self.tok_cur = 0; self.tok_prev = 0
        self.ready = True
        torch.save({'mu': self.mu.cpu(), 's': self.s, 'fw': fw, 'q': self.q}, f'{args.work}/norm_{self.name}.pt')
        log(ev='init', sae=self.name, s=self.s, mu_norm=float(self.mu.norm()))


    # ---- re-initialise latents that can no longer fire (no activation and no positive pre-activation on the buffer)
    @torch.no_grad()
    def resample_dead(self, W, We, b_enc, rs):
        dev = self.dev; n = self.fill; t0 = time.time()
        We16 = We.to(BF); Wd16 = W.to(BF); be16 = b_enc.to(BF)
        cnt = torch.zeros(M, dtype=torch.long, device=dev); mx = torch.full((M,), -1e9, device=dev)
        rn = torch.empty(n, device=dev); thr = 0.0; e2 = 0.0; x2 = 0.0
        for c in range(0, n, 8192):
            xn = (self.buf[c:c + 8192].float() - self.mu) * (1.0 / self.s)
            pre = xn.to(BF) @ We16.t(); pre += be16
            mx = torch.maximum(mx, pre.max(0).values.float())
            vals, idx = pre.topk(K, dim=1); vals = vals.clamp_min_(0)
            cnt += torch.bincount(idx[vals > 0], minlength=M)
            F = torch.zeros(xn.shape[0], M, dtype=BF, device=dev).scatter_(1, idx, vals)
            e = xn - (F @ Wd16).float()
            rn[c:c + 8192] = e.norm(dim=1); thr += float(vals[:, -1].float().sum())
            e2 += float(e.pow(2).sum()); x2 += float(xn.pow(2).sum())
            del pre, F, e, vals, idx
        thr /= n
        silent = cnt == 0
        rpre = self.hp.get('resample_pre', args.resample_pre)
        dead = (silent & (mx <= rpre * thr)).nonzero().squeeze(1)
        ncand = dead.numel()
        if args.resample_caps:
            cap = json.load(open(args.resample_caps)).get(str(self.L))
            if cap is not None and ncand > int(cap):
                dead = dead[torch.randperm(ncand, device=dev)[:int(cap)]]
        nd = dead.numel()
        live_norm = float(We[cnt > 0].norm(dim=1).mean())
        info = dict(ev='resample', sae=self.name, silent=int(silent.sum()), dead=nd, ncand=ncand, thr=thr, rpre=rpre, live_enc_norm=live_norm,
                    buf_fvu=e2 / max(x2, 1e-9), mx_q=[float(v) for v in torch.quantile(mx[silent].float(), torch.tensor([0.1, 0.5, 0.9, 0.99], device=dev))] if int(silent.sum()) > 0 else [])
        if nd == 0:
            log(**info, placed=0); return 0
        # candidate tokens: probability ~ squared residual norm (clipped at the 99th percentile), without replacement
        w = rn.clamp(max=float(torch.quantile(rn[torch.randperm(n, device=dev)[:100000]], 0.99))).pow(2)
        nc = min(n, 3 * nd + 2000)
        g = torch.Generator(device=dev); g.manual_seed(1234 + self.L)
        cand = torch.multinomial(w, nc, replacement=False, generator=g)
        U = torch.empty(nc, D, device=dev)
        for c in range(0, nc, 8192):
            ii = cand[c:c + 8192]
            xn = (self.buf[ii].float() - self.mu) * (1.0 / self.s)
            pre = xn.to(BF) @ We16.t(); pre += be16
            vals, idx = pre.topk(K, dim=1); vals = vals.clamp_min_(0)
            F = torch.zeros(xn.shape[0], M, dtype=BF, device=dev).scatter_(1, idx, vals)
            e = xn - (F @ Wd16).float()
            U[c:c + 8192] = e / e.norm(dim=1, keepdim=True).clamp_min(1e-8)
            del pre, F, e, vals, idx
        # greedy diversity filter: keep a candidate only if its cosine to every kept one is below resample_cos
        U16 = U.to(BF); blocked = torch.zeros(nc, dtype=torch.bool, device=dev); keep = []
        for c in range(0, nc, 2048):
            G = (U16[c:c + 2048] @ U16.t()).float()                  # [2048, nc]
            Gb = G > args.resample_cos
            for r in range(G.shape[0]):
                j = c + r
                if blocked[j]: continue
                keep.append(j)
                if len(keep) >= nd: break
                blocked |= Gb[r]
                blocked[j] = True
            del G, Gb
            if len(keep) >= nd: break
        kp = torch.tensor(keep, device=dev, dtype=torch.long); m = kp.numel()
        tgt = dead[torch.randperm(nd, device=dev)[:m]]
        W[tgt] = U[kp]; We[tgt] = U[kp] * (rs * live_norm); b_enc[tgt] = 0.0
        log(**info, placed=m, cands=nc, secs=time.time() - t0)
        say(f'resample {self.name}: silent {info["silent"]} cand {ncand} dead {nd} placed {m} thr {thr:.4f} live_enc_norm {live_norm:.3f} buf_fvu {info["buf_fvu"]:.4f} ({time.time() - t0:.1f}s)')
        del U, U16, We16, Wd16
        return m

    # ---- data in
    def consume(self, x, tag, st):
        if tag[0] == 'eval':
            if self.ready:
                self.eval_batch(x, tag[1], st['pos0v'])
            return
        n = x.shape[0]
        if not self.ready:
            m = min(n, args.buf - self.fill)
            self.buf[self.fill:self.fill + m] = x[:m]; self.fill += m
            if self.fill >= args.buf:
                self.calibrate_and_init()
            return
        idx = torch.randperm(args.buf, device=self.dev)[:n]
        out = self.buf[idx]
        self.buf[idx] = x
        pend = out if self.carry is None else torch.cat([self.carry, out], 0)
        while pend.shape[0] >= NB:
            self.train_step(pend[:NB]); pend = pend[NB:]
        self.carry = pend.clone() if pend.shape[0] else None

    # ---- shared forward (bf16 matmuls, fp32 everything else)
    def fwd(self, x):
        xn = (x.float() - self.mu) * (1.0 / self.s)
        if self.A16 is not None:
            xn = (xn.to(BF) @ self.A16).float()
        xc16 = (xn - self.b_dec).to(BF)
        We16 = self.W_enc.to(BF); Wd16 = self.W_dec.to(BF)
        pre = xc16 @ We16.t(); pre += self.b_enc.to(BF)
        vals, idx = pre.topk(K, dim=1)
        vals = vals.clamp_min_(0)
        F = torch.zeros(x.shape[0], M, dtype=BF, device=self.dev).scatter_(1, idx, vals)
        e = (F @ Wd16).float() + self.b_dec - xn
        return xn, xc16, We16, Wd16, pre, vals, idx, F, e

    def train_step(self, x):
        dev, hp = self.dev, self.hp
        self.step_n += 1
        lr = lr_now(self.step_n, hp)
        for gp in self.opt.param_groups:
            gp['lr'] = lr
        n = x.shape[0]
        xn, xc16, We16, Wd16, pre, vals, idx, F, e = self.fwd(x)
        denom = (xn - xn.mean(0)).pow(2).sum()
        loss = e.pow(2).sum() / denom
        # gradients are those of n * FVU (n = tokens per step): Adam is scale-invariant apart from eps, and at the
        # scale of plain FVU (elements ~1e-6..1e-9) eps = 1e-8 would damp the updates of rarely active latents
        gs = hp.get('gscale', float(n))
        if self.A2 is not None:
            eA = e @ self.A2
            self.wloss = float((eA * e).sum() / denom)
            Gm = eA * (2.0 * gs / denom)
            del eA
        else:
            Gm = e * (2.0 * gs / denom)
        G16 = Gm.to(BF)
        gWd = (F.t() @ G16).float()
        del F
        Dm = G16 @ Wd16.t()
        dv = Dm.gather(1, idx) * (vals > 0)
        del Dm
        Dp = torch.zeros(n, M, dtype=BF, device=dev).scatter_(1, idx, dv)
        gWe = (Dp.t() @ xc16).float()
        del Dp
        gbe = torch.zeros(M, device=dev).index_add_(0, idx.reshape(-1), dv.reshape(-1).float())
        gbd = Gm.sum(0) - gbe @ self.W_enc
        act = idx[vals > 0]
        self.last_fired[act] = self.step_n
        bc = torch.bincount(act, minlength=M)
        self.fire_cnt += bc; self.fire_tok += n
        self.cnt_cur += bc; self.tok_cur += n
        del bc
        if self.step_n % max(args.dead_steps // 2, 1) == 0:      # rotate the two half windows
            self.cnt_prev, self.cnt_cur = self.cnt_cur, self.cnt_prev
            self.cnt_cur.zero_(); self.tok_prev = self.tok_cur; self.tok_cur = 0
        aux_alpha = hp.get('aux_alpha', args.aux_alpha)
        dfreq = hp.get('dead_freq', args.dead_freq)
        amax = int(hp.get('aux_max', args.aux_max)); kaux = int(hp.get('k_aux', args.k_aux))
        if aux_alpha > 0 and self.step_n > args.dead_steps:
            if dfreq > 0:
                didx = ((self.cnt_prev + self.cnt_cur).float() < dfreq * (self.tok_prev + self.tok_cur)).nonzero().squeeze(1)
            else:
                didx = ((self.step_n - self.last_fired) > args.dead_steps).nonzero().squeeze(1)
            nd = didx.numel(); self.n_dead = nd
            if nd > 0:
                if nd > amax:
                    didx = didx[torch.randperm(nd, device=dev)[:amax]]
                ns = didx.numel(); ka = min(kaux, ns); scale = min(nd / kaux, 1.0)
                av, ai = pre.index_select(1, didx).topk(ka, dim=1)
                av = av.clamp_min_(0)
                Fa = torch.zeros(n, ns, dtype=BF, device=dev).scatter_(1, ai, av)
                Wdd = Wd16[didx]
                ea = (Fa @ Wdd).float() + e                 # e_hat - (x - x_hat), residual detached
                self.aux_acc += ea.pow(2).sum() / denom
                Ga16 = (ea * (2.0 * aux_alpha * scale * gs / denom)).to(BF)
                gWd.index_add_(0, didx, (Fa.t() @ Ga16).float())
                dva = (Ga16 @ Wdd.t()).gather(1, ai) * (av > 0)
                Dpa = torch.zeros(n, ns, dtype=BF, device=dev).scatter_(1, ai, dva)
                gWe.index_add_(0, didx, (Dpa.t() @ xc16).float())
                gbe.index_add_(0, didx, Dpa.float().sum(0))
                del Fa, Dpa, ea, Ga16
        del pre, e, Gm, G16
        Wd = self.W_dec.data
        gWd.addcmul_(Wd, (gWd * Wd).sum(1, keepdim=True), value=-1.0)   # drop the component parallel to each row
        self.W_enc.grad, self.b_enc.grad, self.W_dec.grad, self.b_dec.grad = gWe, gbe, gWd, gbd
        self.opt.step()
        Wd.div_(Wd.norm(dim=1, keepdim=True).clamp_min_(1e-8))
        self.loss_acc += loss; self.loss_cnt += 1
        if self.step_n % 50 == 0:
            self.loss_last = float(self.loss_acc) / self.loss_cnt; self.aux_last = float(self.aux_acc) / self.loss_cnt
            self.loss_acc.zero_(); self.aux_acc.zero_(); self.loss_cnt = 0
            rec = dict(ev='train', sae=self.name, step=self.step_n, fvu=self.loss_last, aux=self.aux_last, lr=lr,
                       dead=self.n_dead)
            if self.A2 is not None:
                rec['wfvu'] = self.wloss
            if self.step_n % args.stat_every == 0:
                fr = self.fire_cnt.float() / max(self.fire_tok, 1)
                rec.update(never=int((self.fire_cnt == 0).sum()), dense10=int((fr > 0.1).sum()),
                           rare=int((fr < 1e-6).sum()), rare3=int((fr < 3e-6).sum()), rare10=int((fr < 1e-5).sum()), win_tok=self.fire_tok)
                self.fire_cnt.zero_(); self.fire_tok = 0
            log(**rec)

    # ---- evaluation on held-out dev splits (bf16 matmuls; the grader-based check is separate)
    def eval_begin(self):
        self.ev = {}
    def eval_batch(self, x, sid, pos0):
        dev = self.dev
        if sid not in self.ev:
            z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)
            self.ev[sid] = dict(n=0, sx=z(D), sxx=z(D), see=z(()), n1=0, sx1=z(D), sxx1=z(D), see1=z(()),
                                l0=0, fire=torch.zeros(M, dtype=torch.long, device=dev))
        a = self.ev[sid]
        for c in range(0, x.shape[0], 8192):
            xb = x[c:c + 8192]; p0 = pos0[c:c + 8192]
            xn, xc16, We16, Wd16, pre, vals, idx, F, e = self.fwd(xb)
            del pre, F
            if self.Ainv is not None:
                e = e @ self.Ainv
            x64 = xb.double(); e2 = (e.double() * self.s).pow(2).sum(1)
            keep = (~p0).double()
            a['n'] += xb.shape[0]; a['sx'] += x64.sum(0); a['sxx'] += (x64 * x64).sum(0); a['see'] += e2.sum()
            a['n1'] += int(keep.sum()); a['sx1'] += (x64 * keep[:, None]).sum(0)
            a['sxx1'] += (x64 * x64 * keep[:, None]).sum(0); a['see1'] += (e2 * keep).sum()
            actm = vals > 0
            a['l0'] += int(actm.sum()); a['fire'] += torch.bincount(idx[actm], minlength=M)
    def eval_end(self):
        out = {}
        for sid, a in self.ev.items():
            tot = (a['sxx'] - a['sx'] ** 2 / a['n']).sum(); tot1 = (a['sxx1'] - a['sx1'] ** 2 / max(a['n1'], 1)).sum()
            fr = a['fire'].float() / a['n']
            out[sid] = dict(fvu=float(a['see'] / tot), fvu_ex0=float(a['see1'] / tot1), l0=a['l0'] / a['n'],
                            dead=int((a['fire'] == 0).sum()), dense10=int((fr > 0.1).sum()), n=a['n'])
        self.ev = {}
        return out

    # ---- export (contract format) and public codes from the in-memory training-time parameters, fp32
    def public_codes(self):
        x = self.pub.to(self.dev).float()
        xn = (x - self.mu) * (1.0 / self.s)
        if self.A is not None:
            xn = xn @ self.A
        pre = torch.addmm(self.b_enc.data, xn - self.b_dec.data, self.W_enc.data.t())
        vals, idx = torch.topk(torch.relu(pre), K, dim=1)
        return idx.to(torch.int32).cpu(), vals.float().clamp_min(0).cpu()
    def export(self, label):
        s = self.s
        be = self.b_enc.data.cpu().clone()
        if self.A is None:
            We = (self.W_enc.data / s).cpu(); Wd = (self.W_dec.data * s).cpu(); bd = (self.mu + s * self.b_dec.data).cpu()
        else:
            We = ((self.W_enc.data @ self.A) / s).cpu(); Wd = ((self.W_dec.data @ self.Ainv) * s).cpu()
            bd = (self.mu + s * (self.Ainv @ self.b_dec.data)).cpu()
        pi, pv = self.public_codes()
        L, out = self.L, (args.out if args.saes == 'all' else f'{args.out}/v{self.vidx}')
        os.makedirs(out, exist_ok=True)
        def job():
            tmp = f'{out}/.tmp_layer_{L:02d}'; dst = f'{out}/layer_{L:02d}'; old = f'{out}/.old_layer_{L:02d}'
            shutil.rmtree(tmp, ignore_errors=True); shutil.rmtree(old, ignore_errors=True)
            sae_io.write_dictionary(tmp, L, 'topk', We, be, Wd, bd, k=K)
            os.makedirs(f'{out}/public_codes', exist_ok=True)
            save_file({'indices': pi, 'values': pv}, f'{out}/public_codes/.tmp_layer_{L:02d}.safetensors')
            if os.path.exists(dst):
                os.rename(dst, old)
            os.rename(tmp, dst)
            os.chmod(f'{dst}/sae.safetensors', 0o644); os.chmod(f'{dst}/cfg.json', 0o644)
            os.chmod(f'{out}/public_codes/.tmp_layer_{L:02d}.safetensors', 0o644)
            os.replace(f'{out}/public_codes/.tmp_layer_{L:02d}.safetensors', f'{out}/public_codes/layer_{L:02d}.safetensors')
            shutil.rmtree(old, ignore_errors=True)
            log(ev='exported', layer=L, label=label, step=self.step_n)
        WRITEQ.put(job)

# which dictionaries to train
specs = []
if args.saes == 'all':
    specs = [(i, {}) for i in range(52)]
else:
    for s_ in args.saes.split(';'):
        parts = s_.split(':'); hp = {}
        if len(parts) > 1:
            for kv in parts[1].split(','):
                k_, v_ = kv.split('='); hp[k_] = float(v_) if k_ != 'seed' else int(v_)
        specs.append((int(parts[0]), hp))
SAES = {i: [] for i in range(52)}
ALL = []
for j, (layer, hp) in enumerate(specs):
    hp = dict({'lr': args.lr}, **hp)
    name = f'{layer:02d}' + ('' if not SAES[layer] else chr(ord('a') + len(SAES[layer])))
    s_ = SAE(layer, layer_dev[layer], hp, name, primary=not SAES[layer])
    s_.vidx = len(SAES[layer])
    SAES[layer].append(s_); ALL.append(s_)
say('dictionaries:', [s_.name for s_ in ALL])

# ------------------------------------------------------------------------------------------------ pipeline
Q = [queue.Queue(maxsize=3) for _ in range(G)]
SINK = queue.Queue()
RESULTS = {}
FAILED = threading.Event()
stage_time = [[0.0, 0.0] for _ in range(G)]

def stage(g):
    dev = devs[g]
    try:
        with torch.no_grad():
            while True:
                item = Q[g].get()
                kind = item[0]
                if kind == 'batch':
                    tag, payload = item[1], item[2]
                    if g == 0:
                        ids = torch.from_numpy(payload[0]).to(dev); lens = torch.from_numpy(payload[1]).to(dev)
                        ctx = R.prepare(ids)
                        T = ids.shape[1]
                        valid = torch.arange(T, device=dev)[None, :] < lens[:, None]
                        h = ctx.h0
                        st = dict(pos=ctx.position_ids, masks=ctx.mask_map, pe=ctx.position_embeddings, valid=valid)
                    else:
                        h, st = payload
                    if tag[0] == 'eval':
                        p0 = torch.zeros_like(st['valid']); p0[:, 0] = True
                        st['pos0v'] = p0[st['valid']]
                    t0 = time.perf_counter(); tm = 0.0
                    for i in stage_layers[g]:
                        if i > args.stop_layer:
                            break
                        t1 = time.perf_counter()
                        h = lm.layers[i](h, attention_mask=st['masks'][layer_types[i]],
                                         position_embeddings=st['pe'] if rope_on[i] else None,
                                         position_ids=st['pos'], past_key_values=None)
                        if tag[0] == 'probe':
                            ref = load_file(f'/data/public_batch_v1/acts/layer_{i:02d}.safetensors')['acts'].to(dev)
                            got = h.reshape(-1, D)
                            rel = float((got.float() - ref.float()).norm() / ref.float().norm())
                            RESULTS.setdefault('probe', {})[i] = (rel, bool((got == ref).all()))
                        elif SAES[i]:
                            x = h[st['valid']]
                            torch.cuda.synchronize(dev); tm += time.perf_counter() - t1
                            for s_ in SAES[i]:
                                s_.consume(x, tag, st)
                            continue
                        torch.cuda.synchronize(dev); tm += time.perf_counter() - t1
                    torch.cuda.synchronize(dev)
                    stage_time[g][0] += tm; stage_time[g][1] += time.perf_counter() - t0 - tm
                    if g + 1 < G:
                        st.pop('pos0v', None)
                        Q[g + 1].put(('batch', tag, (h.to(devs[g + 1]), mv(st, devs[g + 1]))))
                    else:
                        SINK.put(('batch', tag, int(st['valid'].sum())))
                else:
                    if g + 1 < G:
                        Q[g + 1].put(item)          # pass control on first so that all stages act concurrently
                    mine = [s_ for i in stage_layers[g] for s_ in SAES[i]]
                    if kind == 'export':
                        for s_ in mine:
                            if s_.ready and (s_.primary or args.saes != 'all') and not args.no_export:
                                s_.export(item[1])
                    elif kind == 'eval_begin':
                        for s_ in mine:
                            s_.eval_begin()
                    elif kind == 'eval_end':
                        for s_ in mine:
                            if s_.ready:
                                RESULTS.setdefault(('eval', item[1]), {})[s_.name] = s_.eval_end()
                    if g + 1 == G:
                        SINK.put(item)
                    if kind == 'stop':
                        break
    except Exception:
        traceback.print_exc(); FAILED.set(); os._exit(1)

def sink():
    ntok = 0; nb = 0; t_last = time.time(); tok_last = 0; by_src = {}
    while True:
        item = SINK.get()
        kind = item[0]
        if kind == 'batch':
            if item[1][0] == 'train':
                ntok += item[2]; nb += 1; by_src[item[1][1]] = by_src.get(item[1][1], 0) + item[2]
                if nb % 100 == 0:
                    now = time.time(); rate = (ntok - tok_last) / (now - t_last); t_last, tok_last = now, ntok
                    ls = [(s_.name, round(s_.loss_last, 4)) for s_ in ALL]
                    show = ls if len(ls) <= 12 else ls[::6]
                    say(f'batches={nb} tokens={ntok/1e6:.1f}M rate={rate:.0f} tok/s step={ALL[0].step_n} '
                        f'dead={sum(s_.n_dead for s_ in ALL)} fvu={show}')
                    log(ev='progress', batches=nb, tokens=ntok, rate=rate, by_src=by_src,
                        stage_time=[[round(a, 1), round(b, 1)] for a, b in stage_time])
        elif kind == 'eval_end':
            time.sleep(0.5)
            res = RESULTS.pop(('eval', item[1]), {})
            log(ev='eval', id=item[1], tokens=ntok, res=res)
            for sid in ('val_r', 'val_a', 'val_w'):
                v = [(n_, r[sid]['fvu']) for n_, r in sorted(res.items()) if sid in r]
                if v:
                    say(f'EVAL {item[1]} {sid}: mean fvu={np.mean([x for _, x in v]):.4f} max={max(v, key=lambda t: t[1])} '
                        f'dead_mean={np.mean([r[sid]["dead"] for r in res.values()]):.0f} '
                        f'dense_max={max(r[sid]["dense10"] for r in res.values())}')
        elif kind == 'export':
            say('export requested:', item[1], 'tokens', ntok)
        elif kind == 'stop':
            break

def read_ctl():
    try:
        c = json.load(open(f'{args.work}/control.json'))
        CTL.update({k: v for k, v in c.items() if k in ('end_time', 'lr_scale', 'stop', 'export_now', 'eval_now', 'weights')})
    except Exception:
        pass

def feeder():
    ensure_fwrows()
    w = {k: float(v) for k, v in (kv.split('=') for kv in args.weights.split(','))}
    names = [n for n in w if w[n] > 0]
    src = {n: Source(n, args.seed + 7 * j) for j, n in enumerate(names)}
    for n in names:
        say(f'source {n}: {len(src[n].lens)} seqs, {src[n].lens.sum()/1e6:.1f}M tokens, weight {w[n]}')
    ev_batches = []
    for sid in ('val_r', 'val_a', 'val_w'):
        s_ = Source(sid, 0)
        for b in s_.pack(np.argsort(s_.lens, kind='stable')):
            ev_batches.append((sid, s_.make(b)))
    rng = np.random.default_rng(args.seed)
    if args.selftest:
        ids = np.load('/data/public_batch_v1/tokens.npy').astype(np.int64).reshape(4, 256)
        Q[0].put(('batch', ('probe',), (ids, np.full(4, 256, np.int64))))
    TRAIN_T0[0] = time.time()
    next_eval = time.time() + args.eval_every; next_export = time.time() + args.first_export
    n_eval = 0; n_exp = 0; seen_exp = 0; seen_eval = 0; nb = 0
    def do_eval(label):
        Q[0].put(('eval_begin', label))
        for sid, (ids, lens) in ev_batches:
            Q[0].put(('batch', ('eval', sid), (ids, lens)))
        Q[0].put(('eval_end', label))
    while True:
        now = time.time()
        if nb % 20 == 0:
            read_ctl()
            if isinstance(CTL.get('weights'), dict):
                w.update({k: float(v) for k, v in CTL['weights'].items() if k in src})
        if now >= CTL['end_time'] or CTL.get('stop') or FAILED.is_set():
            break
        if args.sched_steps and ALL[0].step_n >= args.sched_steps:
            break
        if now >= next_eval or CTL.get('eval_now', 0) > seen_eval:
            seen_eval = CTL.get('eval_now', 0); n_eval += 1; do_eval(f'e{n_eval}'); next_eval = time.time() + args.eval_every
        if now >= next_export or CTL.get('export_now', 0) > seen_exp:
            seen_exp = CTL.get('export_now', 0); n_exp += 1; Q[0].put(('export', f'x{n_exp}')); next_export = time.time() + args.export_every
        pr = np.array([w[n] for n in names]); pr = pr / pr.sum()
        n = names[int(rng.choice(len(names), p=pr))]
        ids, lens = src[n].next()
        Q[0].put(('batch', ('train', n), (ids, lens))); nb += 1
    do_eval('final')
    Q[0].put(('export', 'final'))
    Q[0].put(('stop',))
    log(ev='feeder_done', epochs={n: src[n].epoch for n in names}, served={n: src[n].tok_served for n in names})

threads = [threading.Thread(target=stage, args=(g,), daemon=True) for g in range(G)]
threads += [threading.Thread(target=sink, daemon=True), threading.Thread(target=feeder, daemon=True)]
wt = [threading.Thread(target=writer, daemon=True) for _ in range(6)]
for t in threads + wt:
    t.start()
for t in threads:
    t.join()
if 'probe' in RESULTS:
    pr = RESULTS['probe']
    say('PROBE vs public acts: max rel err', max(v[0] for v in pr.values()), 'exact layers', sum(v[1] for v in pr.values()), '/', len(pr))
    log(ev='probe', res={str(k): v for k, v in pr.items()})
WRITEQ.join()
say('done; steps', [(s_.name, s_.step_n) for s_ in ALL][:8], 'stage_time', [[round(a), round(b)] for a, b in stage_time])
