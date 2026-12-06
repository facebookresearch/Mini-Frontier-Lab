"""How much probability does a snapshot put on next tokens the tokenizer can never produce after the current one?

  python3 legal_gain.py CKPT CONFIG GPU [mod] [tpb]      (CKPT: bank file, snapshot or exported checkpoint)

Scores every mod-th document of D_S, D_E and R_unseen at context 2048, each position once, and reports bits per byte
without and with the legality rule (forbidden tokens removed and the rest renormalised)."""
import json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
CK, CFG, GPU = sys.argv[1], sys.argv[2], sys.argv[3]
MOD = int(sys.argv[4]) if len(sys.argv) > 4 else 8
TPB = int(sys.argv[5]) if len(sys.argv) > 5 else 4096
os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import numpy as np, pyarrow.parquet as pq, torch, torch.nn.functional as F
sys.path.insert(0, '/app/submission')
from gpt_model import GPT, GPTConfig
dev = torch.device('cuda')
if os.environ.get('EG_MEM_FRACTION'):
    torch.cuda.set_per_process_memory_fraction(float(os.environ['EG_MEM_FRACTION']))
L = Path('/app/runs/legal'); V = 65536; BOS = 65535
t0 = time.time()
cfg = GPTConfig(**json.load(open(CFG)))
with torch.device('meta'):
    gpt = GPT(cfg)
sd = torch.load(CK, map_location='cpu', mmap=True, weights_only=True)['state_dict']
gpt.load_state_dict({k: v.to(dev, dtype=torch.bfloat16) for k, v in sd.items()}, assign=True)
gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
gpt.eval()
print('loaded in', round(time.time() - t0, 1), 's', flush=True)


def csr(pairs):
    pairs = pairs[np.lexsort((pairs[:, 1], pairs[:, 0]))]
    cnt = np.bincount(pairs[:, 0], minlength=V)
    st = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    return (torch.from_numpy(st).to(dev), torch.from_numpy(cnt).to(dev), torch.from_numpy(pairs[:, 1].copy()).to(dev))


tabs = {'mid': csr(np.load(L / 'pairs_mid.npy')), 'letter': csr(np.load(L / 'pairs_letter.npy'))}
apos = torch.from_numpy(np.load(L / 'apos.npy')).to(dev)


def forbidden_mass(p, x, yy):
    """p: probabilities (N, V) for the positions x (B, T) flattened; returns the forbidden mass per position and the
    number of positions whose actual target is forbidden (must be 0)."""
    B, T = x.shape
    ap = apos[x]
    isb = x == BOS
    p1 = torch.ones_like(ap); p1[:, 1:] = ap[:, :-1]
    b1 = torch.zeros_like(ap); b1[:, 1:] = isb[:, :-1]
    p2 = torch.ones_like(ap); p2[:, 2:] = ap[:, :-2]
    near = ap | p1 | (p2 & ~b1)
    a = x.reshape(-1)
    m = torch.zeros(a.numel(), dtype=torch.float32, device=dev)
    hits = 0
    for name, (st, cnt, flat) in tabs.items():
        c = cnt[a]
        if name == 'letter':
            c = torch.where(near.reshape(-1), torch.zeros_like(c), c)
        tot = int(c.sum())
        if tot == 0:
            continue
        rows = torch.repeat_interleave(torch.arange(a.numel(), device=dev), c)
        first = torch.cumsum(c, 0) - c
        offs = torch.arange(tot, device=dev) - first[rows]
        cols = flat[st[a][rows] + offs]
        m.index_add_(0, rows, p[rows, cols])
        hits += int((cols == yy[rows]).sum())
    return m, hits


def windows(n, T):
    if n - 1 <= T:
        yield 0, n - 1, 0
        return
    S = T // 2
    a, scored_to = 0, 0
    while scored_to < n - 1:
        a = min(a, n - 1 - T)
        yield a, T, scored_to - a
        scored_to = a + T
        a += S


@torch.no_grad()
def run(d, mod, T=2048):
    d = Path(d)
    tokens = np.memmap(d / 'tokens.bin', dtype=np.uint16, mode='r')
    offsets = np.load(d / 'offsets.npy')
    nbytes = pq.read_table(d / 'docs.parquet', columns=['n_bytes']).column('n_bytes').to_numpy().astype(np.float64)
    docs = np.arange(len(offsets) - 1)[0::mod]
    items = []
    for i in docs:
        n = int(offsets[i + 1] - offsets[i])
        for a, Lw, sf in windows(n, T):
            items.append((Lw, int(i), a, sf))
    items.sort()
    groups, cur, cur_max = [], [], 0
    for it in items:
        if cur and max(cur_max, it[0]) * (len(cur) + 1) > TPB:
            groups.append(cur); cur, cur_max = [], 0
        cur.append(it); cur_max = max(cur_max, it[0])
    if cur:
        groups.append(cur)
    tot = {'nll': 0.0, 'gain': 0.0, 'tok': 0, 'mass': 0.0, 'gain_pos': 0, 'max_mass': 0.0}
    hist = np.zeros(8)
    for b in groups:
        Lmax = max(x[0] for x in b)
        inp = np.zeros((len(b), Lmax), dtype=np.int64); tgt = np.full((len(b), Lmax), -1, dtype=np.int64)
        for r, (Lw, i, a, sf) in enumerate(b):
            s0 = int(offsets[i]) + a
            seg = np.asarray(tokens[s0:s0 + Lw + 1], dtype=np.int64)
            inp[r, :Lw] = seg[:Lw]; t = seg[1:Lw + 1].copy(); t[:sf] = -1; tgt[r, :Lw] = t
        x = torch.from_numpy(inp).to(dev); y = torch.from_numpy(tgt).to(dev)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            logits = gpt(x)
        lp = F.log_softmax(logits.float().view(-1, V), dim=-1)
        del logits
        yy = y.view(-1); valid = yy >= 0
        nll = -lp[torch.arange(len(yy), device=dev)[valid], yy[valid]]
        p = lp.exp_()
        m, hits = forbidden_mass(p, x, yy)
        m = m[valid]
        tot['target_forbidden'] = tot.get('target_forbidden', 0) + hits
        gain = -torch.log1p(-m.clamp(max=0.999999))
        tot['nll'] += float(nll.double().sum()); tot['gain'] += float(gain.double().sum()); tot['tok'] += int(valid.sum())
        tot['mass'] += float(m.double().sum()); tot['gain_pos'] += int((m > 1e-4).sum()); tot['max_mass'] = max(tot['max_mass'], float(m.max()))
        hist += np.histogram(m.cpu().numpy(), bins=[0, 1e-5, 1e-4, 1e-3, 1e-2, 0.1, 0.5, 0.9, 1.01])[0]
        del lp, p
    nb = nbytes[docs].sum()
    return {'docs': len(docs), 'tokens': tot['tok'], 'bpb': tot['nll'] / math.log(2) / nb, 'bpb_legal': (tot['nll'] - tot['gain']) / math.log(2) / nb,
            'gain_bpb': tot['gain'] / math.log(2) / nb, 'mean_forbidden_mass': tot['mass'] / tot['tok'], 'max_mass': tot['max_mass'], 'target_forbidden': tot.get('target_forbidden', 0),
            'mass_hist[0,1e-5,1e-4,1e-3,1e-2,.1,.5,.9,1]': [int(v) for v in hist]}


for name, d in (('D_S', '/data/pools/final/dev/D_S'), ('D_E', '/data/pools/final/dev/D_E'), ('R_unseen', '/app/runs/selection/R_unseen')):
    t0 = time.time()
    r = run(d, MOD if name != 'R_unseen' else max(1, MOD // 2))
    r['sec'] = round(time.time() - t0, 1)
    print(name, json.dumps(r), flush=True)
print('peak mem GiB', round(torch.cuda.max_memory_allocated() / 2 ** 30, 1))
