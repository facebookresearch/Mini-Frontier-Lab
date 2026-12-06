"""Empirical check of the re-encoding table on the pinned tokenizations: at a junction that is certainly inside one
regex piece (a ends with a Latin letter, b starts with one, no apostrophe among the three most recent tokens) the
actual next token must never be one the table forbids.

  python3 scan_reenc.py NAME TOKENS.bin START STOP
"""
import json, sys, time
from pathlib import Path
import numpy as np

L = Path('/app/runs/legal2')
V = 65536
BOS = 65535


def load_table():
    rows, cols, bits = (np.load(L / f'reenc_{n}.npy') for n in ('rows', 'cols', 'bits'))
    table = np.zeros((V, V), dtype=bool)
    dense = np.unpackbits(bits, axis=1)[:, :len(cols)].astype(bool)
    tmp = np.zeros((len(rows), V), dtype=bool)
    tmp[:, cols] = dense
    table[rows] = tmp
    return table.reshape(-1)


def scan(table, apos, path, start, stop, chunk=25_000_000):
    tok = np.memmap(path, dtype=np.uint16, mode='r')
    stop = min(stop, len(tok))
    out = {'tokens': 0, 'viol_safe': 0, 'viol_near_apostrophe': 0, 'safe_letter_junctions': 0, 'examples': []}
    p = start
    while p < stop:
        q = min(p + chunk, stop)
        lo = max(p - 3, 0)
        hi = min(q + 1, len(tok))
        x = np.asarray(tok[lo:hi], dtype=np.int64)
        off = p - lo
        n = (hi - 1) - p                       # pairs (x[off+i], x[off+i+1]) for i < n
        a = x[off:off + n]
        b = x[off + 1:off + 1 + n]
        bad = table[a * V + b]
        ap = apos[x]
        near = ap[off:off + n].copy()
        for d in (1, 2):                        # apostrophe in the previous / second previous token (start of file: treated as apostrophe)
            sh = np.ones(n, dtype=bool)
            if off - d >= 0:
                sh[:] = ap[off - d:off - d + n]
            else:
                sh[d - off:] = ap[:n - (d - off)]
            near |= sh
        out['tokens'] += int(n)
        out['viol_safe'] += int((bad & ~near).sum())
        out['viol_near_apostrophe'] += int((bad & near).sum())
        if (bad & ~near).any() and len(out['examples']) < 20:
            for i in np.nonzero(bad & ~near)[0][:5]:
                out['examples'].append([int(v) for v in x[max(off + i - 3, 0):off + i + 3]])
        p = q
    return out


if __name__ == '__main__':
    name, path, start, stop = sys.argv[1], sys.argv[2], int(float(sys.argv[3])), int(float(sys.argv[4]))
    t0 = time.time()
    apos = np.load('/app/runs/legal/apos.npy')
    table = load_table()
    r = scan(table, apos, path, start, stop)
    r.update(name=name, start=start, stop=stop, sec=round(time.time() - t0, 1))
    open(L / f'scan_{name}.json', 'w').write(json.dumps(r))
    print(json.dumps(r), flush=True)
