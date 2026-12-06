"""The delivered legality.py over every document of a pool (each document as one row starting at its <|bos|>): the
module's own junction rule (rows_for) and its expanded table; counts actual next tokens that the mask covers (must be 0).

  python3 check_module_pools2.py NAME POOL_DIR [MODULE_DIR]
"""
import json, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
name, d = sys.argv[1], sys.argv[2]
sys.path.insert(0, sys.argv[3] if len(sys.argv) > 3 else '/app/submission')
import legality
torch.set_num_threads(6)
L = legality.Legality('/app/submission/tokenizer')
dev = torch.device('cpu')
full, row_index, apos, weights = L._tables(dev)
tok = np.memmap(d + '/tokens.bin', dtype=np.uint16, mode='r')
off = np.load(d + '/offsets.npy')
t0 = time.time()
hits = positions = applied = 0
order = np.argsort(np.diff(off), kind='stable')
B = 256
for s in range(0, len(order), B):
    ids = order[s:s + B]
    n = int(max(off[i + 1] - off[i] for i in ids))
    x = torch.zeros((len(ids), n), dtype=torch.long)
    y = torch.full((len(ids), n), -1, dtype=torch.long)
    for r, i in enumerate(ids):
        seg = torch.from_numpy(np.asarray(tok[off[i]:off[i + 1]], dtype=np.int64))
        x[r, :len(seg)] = seg
        y[r, :len(seg) - 1] = seg[1:]
    rr = L.rows_for(x)
    yy = y.view(-1)
    pos = torch.nonzero(yy >= 0).squeeze(1)
    positions += pos.numel()
    rp, yp = rr[pos], yy[pos]
    applied += int((rp > 0).sum())
    byte = full[rp, yp >> 3].long()
    hits += int(((byte >> (7 - (yp & 7))) & 1).sum())
out = {'pool': name, 'documents': int(len(off) - 1), 'positions': positions, 'positions_with_a_row': applied,
       'actual_next_masked': hits, 'sec': round(time.time() - t0, 1)}
open(f'/app/runs/legal2/modchk2_{name}.json', 'w').write(json.dumps(out))
print(json.dumps(out), flush=True)
