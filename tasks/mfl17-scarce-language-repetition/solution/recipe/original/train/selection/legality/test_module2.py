"""Checks of the delivered legality module (re-encoding table).

 1. the table against an independent pure-Python implementation of the tokenizer's merge procedure, and that
    implementation against tiktoken, on random pairs
 2. the old pair table (bytes(a)+bytes(b) in the vocabulary) is contained in the new one
 3. the module's mask against a direct computation with tiktoken at random positions of real text
    (junction rule re-implemented independently, on token bytes)
 4. hand cases around contractions
 5. the scorer's layout (windows of T with stride T/2 from <|bos|>): the actual next token is never masked

  python3 test_module2.py [MODULE_DIR]
"""
import base64, json, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
MOD = sys.argv[1] if len(sys.argv) > 1 else '/app/submission'
sys.path.insert(0, MOD)
import legality
torch.set_num_threads(24)
TOK = '/app/submission/tokenizer'
meta = json.load(open(TOK + '/tokenizer.json'))
ranks = {}
for line in open(TOK + '/tokenizer.tiktoken'):
    k, v = line.split(); ranks[base64.b64decode(k)] = int(v)
by_id = {v: k for k, v in ranks.items()}
import tiktoken
enc = tiktoken.Encoding(name=meta['name'], pat_str=meta['pattern'], mergeable_ranks=ranks, special_tokens=meta['special_tokens'])
V, BOS = 65536, 65535
L = legality.Legality(TOK)
dev = torch.device('cpu')
full, row_index, apos_t, weights = L._tables(dev)
res = {}


def py_bpe(piece):
    """tiktoken's byte_pair_merge, written out: merge the lowest-ranked adjacent pair (leftmost on ties) until none is left."""
    if piece in ranks:
        return [ranks[piece]]
    parts = [piece[i:i + 1] for i in range(len(piece))]
    while True:
        best, bi = None, -1
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and (best is None or r < best):
                best, bi = r, i
        if best is None:
            break
        parts[bi:bi + 2] = [parts[bi] + parts[bi + 1]]
    return [ranks[p] for p in parts]


def table_bit(a, b):
    r = int(row_index[a])
    if r == 0:
        return False
    return bool((int(full[r, b >> 3]) >> (7 - (b & 7))) & 1)


# 1
rng = np.random.default_rng(1)
z = np.load(MOD + '/legality_table.npz')
rows, cols = z['rows'], z['cols']
n_bad_impl = n_bad_table = 0
N1 = 40000
forb = 0
for _ in range(N1):
    a, b = int(rows[rng.integers(len(rows))]), int(cols[rng.integers(len(cols))])
    piece = by_id[a] + by_id[b]
    t1, t2 = enc._encode_single_piece(piece), py_bpe(piece)
    n_bad_impl += t1 != t2
    n_bad_table += table_bit(a, b) != (t2 != [a, b])
    forb += t2 != [a, b]
res['random_pairs'] = {'pairs': N1, 'forbidden': forb, 'tiktoken_vs_python_merge_mismatches': n_bad_impl, 'table_mismatches': n_bad_table}
# longer pieces: the two implementations on real words
words = set()
import pyarrow.parquet as pq
txt = pq.read_table('/data/pools/final/dev/D_S/text.parquet', columns=['text']).column('text').to_pylist()
for t in txt[:400]:
    words.update(t.split())
words = sorted(words)[:60000]
mm = sum(enc._encode_single_piece(w.encode()) != py_bpe(w.encode()) for w in words)
res['whole_words'] = {'words': len(words), 'tiktoken_vs_python_merge_mismatches': mm}
# 2
old = np.load('/app/runs/legal/pairs_letter.npy')
res['old_pairs_contained'] = {'old_pairs': int(len(old)), 'missing_in_new': int(sum(not table_bit(int(a), int(b)) for a, b in old))}
# 3
ends, starts, apos, bos, _ = legality.token_classes(TOK)
start_ids = [int(i) for i in np.nonzero(starts)[0]]
tok = np.memmap('/data/pools/final/dev/D_S/tokens.bin', dtype=np.uint16, mode='r')
off = np.load('/data/pools/final/dev/D_S/offsets.npy')
tokE = np.memmap('/data/pools/final/dev/D_E/tokens.bin', dtype=np.uint16, mode='r')
offE = np.load('/data/pools/final/dev/D_E/offsets.npy')
checked = applicable = mismatch = 0
for (tk, of, docs) in ((tok, off, rng.integers(0, len(off) - 1, 40)), (tokE, offE, rng.integers(0, len(offE) - 1, 40))):
    for i in docs:
        seg = np.asarray(tk[of[i]:of[i + 1]], dtype=np.int64)
        if len(seg) < 40:
            continue
        s0 = int(rng.integers(0, 2)) * int(rng.integers(1, len(seg) - 30))       # half the rows start at <|bos|>, half inside the document
        row = seg[s0:s0 + 200]
        x = torch.from_numpy(row)[None]
        m = L.mask(x)
        for t in rng.integers(0, len(row), 5):
            t = int(t)
            a = int(row[t])
            # independent junction rule on bytes: apostrophe in the three most recent tokens; unknown tokens count as apostrophes
            def has_ap(k):
                if k < 0:
                    return True
                return a_bytes(k).find(b"'") >= 0
            def a_bytes(k):
                return by_id.get(int(row[k]), b'')
            near = has_ap(t) or (has_ap(t - 1) if t >= 1 else True)
            if t >= 2:
                near = near or has_ap(t - 2)
            elif not (t == 1 and int(row[0]) == BOS):
                near = True
            exp = np.zeros(V, dtype=bool)
            if a in by_id and ends[a] and not near:
                ab = by_id[a]
                for b in start_ids:
                    tt = enc._encode_single_piece(ab + by_id[b])
                    if tt != [a, b]:
                        exp[b] = True
                applicable += 1
            got = m[t].numpy() if m is not None else np.zeros(V, dtype=bool)
            mismatch += not np.array_equal(got, exp)
            checked += 1
res['mask_vs_tiktoken'] = {'positions': checked, 'applicable': applicable, 'mismatches': mismatch}
# 4
hand = {}
for text in ("it'supper time", "x'LLama", "don'tell", "we'veal", "I'malone", "they'rested", "o'clock", "l'homme", "gizona'ren", "it’supper"):
    ids = [BOS] + enc.encode_ordinary(text)
    x = torch.tensor(ids)[None]
    m = L.mask(x)
    hits = 0 if m is None else int(m[torch.arange(len(ids) - 1), torch.tensor(ids[1:])].sum())
    hand[text] = {'tokens': [by_id.get(i, b'<bos>').decode('utf-8', 'replace') for i in ids], 'targets_masked': hits,
                  'rows_applied': int((L.rows_for(x) > 0).sum())}
res['hand_cases'] = hand
# 5
lay = {}
for name, tk, of in (('D_S', tok, off), ('D_E', tokE, offE)):
    for T in (2048, 3072):
        hits = pos_n = forb_n = 0
        for i in range(0, len(of) - 1, 25):
            seg = np.asarray(tk[of[i]:of[i + 1]], dtype=np.int64)
            n = len(seg)
            starts_w = [0] if n - 1 <= T else None
            if starts_w is None:
                starts_w, a0, scored = [], 0, 0
                while scored < n - 1:
                    a0 = min(a0, n - 1 - T); starts_w.append(a0); scored = a0 + T; a0 += T // 2
            for a0 in starts_w:
                Lw = min(T, n - 1 - a0)
                x = torch.from_numpy(seg[a0:a0 + Lw])[None]
                y = torch.from_numpy(seg[a0 + 1:a0 + Lw + 1])
                m = L.mask(x)
                if m is None:
                    continue
                hits += int(m[torch.arange(Lw), y].sum()); pos_n += Lw; forb_n += int(m.sum())
        lay[f'{name}_T{T}'] = {'positions': pos_n, 'targets_masked': hits, 'forbidden_per_position': round(forb_n / max(pos_n, 1), 1)}
res['scorer_layout'] = lay
ok = (n_bad_impl == 0 and n_bad_table == 0 and mm == 0 and res['old_pairs_contained']['missing_in_new'] == 0 and mismatch == 0
      and all(v['targets_masked'] == 0 for v in hand.values()) and all(v['targets_masked'] == 0 for v in lay.values()))
res['all_ok'] = bool(ok)
print(json.dumps(res, indent=1, ensure_ascii=False))
open('/app/runs/legal2/test_module2.json', 'w').write(json.dumps(res, indent=1, ensure_ascii=False))
