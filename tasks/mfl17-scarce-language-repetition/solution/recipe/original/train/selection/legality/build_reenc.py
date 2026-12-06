"""Pairwise re-encoding table. Inside one regex piece, tiktoken's BPE repeatedly merges the adjacent pair of parts
with the lowest rank until no adjacent pair is in the vocabulary. No merge ever crosses a boundary between two final
parts, so for any run of consecutive final parts of a piece the merges inside the run are exactly the merges the same
procedure makes on the run's bytes alone: encode_single_piece(bytes(a) + bytes(b)) == [a, b] is NECESSARY for token b
to follow token a inside a piece. This script evaluates that for every (a, b) with a ending in a complete Latin letter
and b starting with one (the junctions that are certainly inside one piece) and stores the pairs that fail.

  python3 build_reenc.py [procs]   ->  reenc_rows.npy (token ids a), reenc_cols.npy (token ids b),
                                       reenc_bits.npy (len(rows) x ceil(len(cols)/8) packed bits, 1 = b cannot follow a)
"""
import base64, json, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np

sys.path.insert(0, '/app/submission')
from legality import _char, _latin_letter   # the delivered definitions of "ends / starts with a Latin letter"

TOK = Path('/app/submission/tokenizer')
OUT = Path('/app/runs/legal2')
meta = json.load(open(TOK / 'tokenizer.json'))
ranks = {}
for line in open(TOK / 'tokenizer.tiktoken'):
    k, v = line.split()
    ranks[base64.b64decode(k)] = int(v)
V = int(meta['vocab_size'])
by_id = [None] * V
for b, i in ranks.items():
    by_id[i] = b
ends = np.array([by_id[i] is not None and _latin_letter(_char(by_id[i], True)) for i in range(V)])
starts = np.array([by_id[i] is not None and _latin_letter(_char(by_id[i], False)) for i in range(V)])
rows = np.nonzero(ends)[0]
cols = np.nonzero(starts)[0]
enc = None


def init():
    global enc
    import tiktoken
    enc = tiktoken.Encoding(name=meta['name'], pat_str=meta['pattern'], mergeable_ranks=ranks, special_tokens=meta['special_tokens'])


def work(chunk):
    out = np.zeros((len(chunk), len(cols)), dtype=bool)
    f = enc._encode_single_piece
    colb = [by_id[j] for j in cols]
    for r, a in enumerate(chunk):
        ab = by_id[a]
        a = int(a)
        row = out[r]
        for c, bb in enumerate(colb):
            t = f(ab + bb)
            if len(t) != 2 or t[0] != a:      # t[0] == a and two tokens implies t[1] == b (same bytes)
                row[c] = True
    return np.packbits(out, axis=1)


if __name__ == '__main__':
    procs = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    print(json.dumps({'rows': len(rows), 'cols': len(cols), 'pairs': int(len(rows)) * int(len(cols))}), flush=True)
    if len(sys.argv) > 2 and sys.argv[2] == 'time':
        init()
        t0 = time.time()
        r = work(rows[1000:1004])
        print('4 rows sec', time.time() - t0, 'forbidden per row', np.unpackbits(r, axis=1).sum(1))
        sys.exit()
    t0 = time.time()
    chunks = [rows[i:i + 64] for i in range(0, len(rows), 64)]
    with Pool(procs, initializer=init) as p:
        parts = p.map(work, chunks, chunksize=1)
    bits = np.concatenate(parts, axis=0)
    np.save(OUT / 'reenc_rows.npy', rows)
    np.save(OUT / 'reenc_cols.npy', cols)
    np.save(OUT / 'reenc_bits.npy', bits)
    n = int(np.unpackbits(bits, axis=1)[:, :len(cols)].sum())
    print(json.dumps({'forbidden_pairs': n, 'fraction': n / (len(rows) * len(cols)), 'sec': round(time.time() - t0, 1)}), flush=True)
