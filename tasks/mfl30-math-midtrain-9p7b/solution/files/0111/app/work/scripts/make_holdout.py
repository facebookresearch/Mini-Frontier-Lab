"""Split the last N docs of a token stream off as a held-out file: <name>__tr (train) and <name>__ho (held out)."""
import numpy as np, sys, json
def split(name, n_ho):
    tok = np.memmap(f'/app/work/tok/{name}.bin', dtype=np.uint32, mode='r'); idx = np.load(f'/app/work/tok/{name}.idx.npy')
    k = len(idx) - 1 - n_ho
    cutp = int(idx[k])
    np.asarray(tok[:cutp]).tofile(f'/app/work/tok/{name}__tr.bin'); np.save(f'/app/work/tok/{name}__tr.idx.npy', idx[:k + 1])
    np.asarray(tok[cutp:]).tofile(f'/app/work/tok/{name}__ho.bin'); np.save(f'/app/work/tok/{name}__ho.idx.npy', idx[k:] - cutp)
    print(json.dumps({'name': name, 'train_docs': k, 'train_tokens': cutp, 'ho_docs': n_ho, 'ho_tokens': int(tok.shape[0] - cutp)}))
for a in sys.argv[1:]:
    n, k = a.split(':'); split(n, int(k))
