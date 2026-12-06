"""Empirical check of the legality rule on the pinned tokenizations: the rule must never forbid a token that occurs."""
import json, sys, time
from pathlib import Path
import numpy as np

L = Path('/app/runs/legal')
V = 65536
pm, pl, po = (np.load(L / f'pairs_{n}.npy') for n in ('mid', 'letter', 'other'))
apos = np.load(L / 'apos.npy')
table = np.zeros(V * V, dtype=np.uint8)          # 1 = mid pair, 2 = letter pair, 3 = other pair
table[po[:, 0] * V + po[:, 1]] = 3
table[pl[:, 0] * V + pl[:, 1]] = 2
table[pm[:, 0] * V + pm[:, 1]] = 1
BOS = 65535


def scan(path, start, stop, chunk=50_000_000):
    tok = np.memmap(path, dtype=np.uint16, mode='r')
    stop = min(stop, len(tok))
    out = {'tokens': 0, 'mid_viol': 0, 'letter_viol_safe': 0, 'letter_viol_apos': 0, 'other_adjacent': 0,
           'safe_letter_positions': 0, 'examples': []}
    p = start
    while p < stop:
        q = min(p + chunk, stop)
        lo = max(p - 3, 0)
        x = np.asarray(tok[lo:q + 1 if q < len(tok) else q], dtype=np.int64)
        off = p - lo
        a = x[off:len(x) - 1] if q < len(tok) else x[off:-1]
        b = x[off + 1:off + 1 + len(a)]
        kind = table[a * V + b]
        kind[(a == BOS) | (b == BOS)] = 0
        ap = apos[x]
        # apostrophe in a, prev, prev2 (a document boundary in between is ignored: conservative either way)
        near = ap[off:off + len(a)].copy()
        for d in (1, 2):
            sh = np.zeros(len(a), dtype=bool)
            src = ap[max(off - d, 0):max(off - d, 0) + len(a)]
            if off - d >= 0:
                sh[:len(src)] = src
            else:
                sh[d - off:] = ap[:len(a) - (d - off)]
            near |= sh
        out['tokens'] += len(a)
        out['mid_viol'] += int((kind == 1).sum())
        lv = kind == 2
        out['letter_viol_safe'] += int((lv & ~near).sum())
        out['letter_viol_apos'] += int((lv & near).sum())
        out['other_adjacent'] += int((kind == 3).sum())
        if (lv & ~near).any() and len(out['examples']) < 20:
            for i in np.nonzero(lv & ~near)[0][:5]:
                out['examples'].append([int(v) for v in x[max(off + i - 3, 0):off + i + 3]])
        p = q
    return out


if __name__ == '__main__':
    name, path, start, stop = sys.argv[1], sys.argv[2], int(float(sys.argv[3])), int(float(sys.argv[4]))
    t0 = time.time()
    r = scan(path, start, stop)
    r.update(name=name, sec=round(time.time() - t0, 1))
    print(json.dumps(r), flush=True)
