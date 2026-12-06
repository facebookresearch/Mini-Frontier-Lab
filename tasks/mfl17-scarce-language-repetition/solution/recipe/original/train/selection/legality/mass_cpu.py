"""CPU measurement (no GPU): probability mass a snapshot puts on next tokens that the re-encoding table forbids,
compared with the pair table already in legality.py.

  python3 mass_cpu.py BANKFILE CONFIG PANEL_DIR MOD MAXTOK [threads]
"""
import json, math, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np, torch
CK, CFG, PANEL, MOD, MAXTOK = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 40)
sys.path.insert(0, '/app/submission')
from gpt_model import GPT, GPTConfig
from legality import Legality
L2 = Path('/app/runs/legal2'); V = 65536
t0 = time.time()
cfg = GPTConfig(**json.load(open(CFG)))
with torch.device('meta'):
    gpt = GPT(cfg)
sd = torch.load(CK, map_location='cpu', mmap=True, weights_only=True)['state_dict']
gpt.load_state_dict({k: v.float() for k, v in sd.items()}, assign=True)
gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
gpt.eval()
LEG = Legality('/app/submission/tokenizer')
rows, cols, bits = (np.load(L2 / f'reenc_{n}.npy') for n in ('rows', 'cols', 'bits'))
row_of = np.full(V, -1, dtype=np.int64); row_of[rows] = np.arange(len(rows))
cols_t = torch.from_numpy(cols)
print('loaded in', round(time.time() - t0, 1), 's', flush=True)
tok = np.memmap(PANEL / 'tokens.bin', dtype=np.uint16, mode='r')
off = np.load(PANEL / 'offsets.npy')
docs = np.arange(len(off) - 1)[::MOD]
tot = {'n': 0, 'nll': 0.0, 'nll_old': 0.0, 'nll_new': 0.0, 'mass_old': 0.0, 'mass_new': 0.0, 'hit_old': 0, 'hit_new': 0, 'applicable': 0}
big = []
with torch.no_grad():
    for di, i in enumerate(docs):
        seg = np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64)[:MAXTOK + 1]
        if len(seg) < 3:
            continue
        x = torch.from_numpy(seg[:-1])[None]
        y = torch.from_numpy(seg[1:])
        logits = gpt(x)[0].float()
        lp = torch.log_softmax(logits, -1)
        p = lp.exp()
        n = len(y)
        nll = -lp[torch.arange(n), y]
        # old rule: the delivered module
        flat = LEG.flat_index(x)
        m_old = torch.zeros(n)
        old_mask = torch.zeros(n * V, dtype=torch.bool)
        if flat is not None:
            old_mask[flat] = True
        old_mask = old_mask.view(n, V)
        m_old = (p * old_mask).sum(1)
        hit_old = old_mask[torch.arange(n), y]
        # new rule: same junction condition (rows where the old module could apply = not near an apostrophe), re-encoding table
        ap = LEG._cpu[3][x[0]]
        p1 = torch.ones_like(ap); p1[1:] = ap[:-1]
        b1 = torch.zeros_like(ap); b1[1:] = (x[0] == LEG.bos)[:-1]
        p2 = torch.ones_like(ap); p2[2:] = ap[:-2]
        near = ap | p1 | (p2 & ~b1)
        r = torch.from_numpy(row_of[seg[:-1]])
        ok = (~near) & (r >= 0)
        new_mask = torch.zeros((n, V), dtype=torch.bool)
        if ok.any():
            sel = torch.nonzero(ok).squeeze(1)
            dense = torch.from_numpy(np.unpackbits(bits[r[sel].numpy()], axis=1)[:, :len(cols)].astype(bool))
            tmp = torch.zeros((len(sel), V), dtype=torch.bool)
            tmp[:, cols_t] = dense
            new_mask[sel] = tmp
        assert bool((new_mask | ~old_mask).all()), 'the re-encoding table must contain the pair table'
        m_new = (p * new_mask).sum(1)
        hit_new = new_mask[torch.arange(n), y]
        tot['n'] += n
        tot['nll'] += float(nll.sum())
        tot['nll_old'] += float((nll + torch.log1p(-m_old.clamp(max=0.999999))).sum())
        tot['nll_new'] += float((nll + torch.log1p(-m_new.clamp(max=0.999999))).sum())
        tot['mass_old'] += float(m_old.sum()); tot['mass_new'] += float(m_new.sum())
        tot['hit_old'] += int(hit_old.sum()); tot['hit_new'] += int(hit_new.sum())
        tot['applicable'] += int(ok.sum())
        k = int(torch.argmax(m_new - m_old))
        big.append((float(m_new[k] - m_old[k]), int(seg[k]), int(seg[k + 1]), int(i), k))
        if di % 5 == 0:
            print(di, len(docs), 'tokens', tot['n'], 'mean mass old %.5f new %.5f' % (tot['mass_old'] / tot['n'], tot['mass_new'] / tot['n']),
                  'sec', round(time.time() - t0, 1), flush=True)
nb = tot['n']
res = {k: v for k, v in tot.items()}
res.update(bits_per_token=tot['nll'] / nb / math.log(2), gain_old_bits_per_token=(tot['nll'] - tot['nll_old']) / nb / math.log(2),
           gain_new_bits_per_token=(tot['nll'] - tot['nll_new']) / nb / math.log(2), mean_mass_old=tot['mass_old'] / nb, mean_mass_new=tot['mass_new'] / nb,
           panel=str(PANEL), ckpt=CK, docs=len(docs), sec=round(time.time() - t0, 1))
print(json.dumps(res), flush=True)
big.sort(reverse=True)
import base64
by_id = {}
for line in open('/app/submission/tokenizer/tokenizer.tiktoken'):
    kk, v = line.split(); by_id[int(v)] = base64.b64decode(kk)
print('largest extra mass positions:', [(round(m, 3), by_id.get(a), by_id.get(b)) for m, a, b, _, _ in big[:15]])
