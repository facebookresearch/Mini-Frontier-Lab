"""CPU measurement (no GPU) with the DELIVERED module (submission/legality.py + legality_table.npz): probability mass
a snapshot puts on next tokens the table excludes, and the bits per token with and without the table.
(mass_cpu.py is the earlier script of 01:30Z: it compared the first pair-table module, now /app/runs/legal, with the
re-encoding table before that table became the delivered module; it does not run against the present module.)

  python3 mass_cpu2.py BANKFILE CONFIG PANEL_DIR MOD MAXTOK [threads]
"""
import json, math, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
import numpy as np, torch
import torch.nn.functional as F
CK, CFG, PANEL, MOD, MAXTOK = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 40)
sys.path.insert(0, '/app/submission')
from gpt_model import GPT, GPTConfig
from legality import Legality
t0 = time.time()
cfg = GPTConfig(**json.load(open(CFG)))
with torch.device('meta'):
    gpt = GPT(cfg)
sd = torch.load(CK, map_location='cpu', mmap=True, weights_only=True)['state_dict']
gpt.load_state_dict({k: v.float() for k, v in sd.items()}, assign=True)
gpt.cos, gpt.sin = gpt._precompute_rotary_embeddings(gpt.rotary_seq_len, cfg.n_embd // cfg.n_head)
gpt.eval()
LEG = Legality('/app/submission/tokenizer')
tok = np.memmap(PANEL / 'tokens.bin', dtype=np.uint16, mode='r')
off = np.load(PANEL / 'offsets.npy')
docs = np.arange(len(off) - 1)[::MOD]
tot = {'n': 0, 'nll': 0.0, 'nll_table': 0.0, 'mass': 0.0, 'hit': 0, 'rows_with_rule': 0}
with torch.no_grad():
    for di, i in enumerate(docs):
        seg = np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64)[:MAXTOK + 1]
        if len(seg) < 3:
            continue
        x = torch.from_numpy(seg[:-1])[None]
        y = torch.from_numpy(seg[1:])
        logits = gpt(x).float()
        n = len(y)
        lp = torch.log_softmax(logits[0], -1)
        nll = -lp[torch.arange(n), y]
        m = LEG.mask(x)
        if m is not None:
            tot['mass'] += float((lp.exp() * m).sum())
            tot['hit'] += int(m[torch.arange(n), y].sum())
            tot['rows_with_rule'] += int(m.any(1).sum())
            LEG.apply_(logits, x, m)
        nll2 = F.cross_entropy(logits[0], y, reduction='none')
        tot['n'] += n; tot['nll'] += float(nll.sum()); tot['nll_table'] += float(nll2.sum())
nb = tot['n']
res = dict(tot)
res.update(bits_per_token=tot['nll'] / nb / math.log(2), bits_per_token_with_table=tot['nll_table'] / nb / math.log(2),
           gain_bits_per_token=(tot['nll'] - tot['nll_table']) / nb / math.log(2), mean_mass=tot['mass'] / nb,
           panel=str(PANEL), ckpt=CK, docs=len(docs), maxtok=MAXTOK, sec=round(time.time() - t0, 1))
print(json.dumps(res), flush=True)
