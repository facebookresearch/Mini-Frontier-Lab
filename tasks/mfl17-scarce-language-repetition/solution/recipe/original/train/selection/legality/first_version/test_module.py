"""Tests of /app/submission/legality.py on CPU: (1) brute-force agreement on sampled windows, (2) no actual next token
of the development sets (documents laid out as the scorer lays them out) is ever forbidden."""
import base64, json, sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else '/app/submission')
import legality
torch.set_num_threads(8)
SUB = sys.argv[1] if len(sys.argv) > 1 else '/app/submission'
L = legality.Legality(SUB + '/tokenizer')
V, BOS = L.vocab, L.bos
toks = {}
for line in open(SUB + '/tokenizer/tokenizer.tiktoken'):
    k, v = line.split()
    toks[base64.b64decode(k)] = int(v)
by_id = {i: b for b, i in toks.items()}


def brute(seq, i):
    """Forbidden next tokens after position i of seq (list of ids; seq[0] may or may not be bos), from first principles."""
    a = seq[i]
    if a == BOS:
        return set()
    # apostrophe among the last three tokens; tokens before the window are unknown (-> skip) unless a bos precedes
    for d in range(3):
        j = i - d
        if j < 0:
            return set()            # unknown token
        if seq[j] == BOS:
            break
        if b"'" in by_id[seq[j]]:
            return set()
    ab = by_id[a]
    try:
        s = ab.decode('utf-8', errors='strict')
        last = s[-1]
    except UnicodeDecodeError:
        # ends or starts inside a character: find the last complete character, if the token ends on one
        last = None
        for k in range(1, 5):
            try:
                c = ab[-k:].decode('utf-8')
                if len(c) == 1:
                    last = c
                break
            except UnicodeDecodeError:
                continue
    if last is None or not (last.isalpha() and ord(last) < 0x250):
        return set()
    out = set()
    for bb, b in toks.items():
        if (ab + bb) in toks:
            try:
                first = None
                for k in range(1, 5):
                    try:
                        c = bb[:k].decode('utf-8')
                        if len(c) == 1:
                            first = c
                        break
                    except UnicodeDecodeError:
                        continue
                if first is not None and first.isalpha() and ord(first) < 0x250:
                    out.add(b)
            except Exception:
                pass
    return out


rng = np.random.default_rng(0)
tok = np.memmap('/data/pools/final/dev/D_S/tokens.bin', dtype=np.uint16, mode='r')
off = np.load('/data/pools/final/dev/D_S/offsets.npy')
tokE = np.memmap('/data/pools/final/dev/D_E/tokens.bin', dtype=np.uint16, mode='r')
offE = np.load('/data/pools/final/dev/D_E/offsets.npy')
# (1) brute force on small windows: document starts and mid-document windows, both languages
n_pos = 0
t0 = time.time()
for trial in range(24):
    tk, of = (tok, off) if trial % 2 == 0 else (tokE, offE)
    d = int(rng.integers(0, len(of) - 1))
    s0, n = int(of[d]), int(of[d + 1] - of[d])
    start = 0 if trial % 4 < 2 else int(rng.integers(0, max(1, n - 12)))
    seq = [int(v) for v in tk[s0 + start:s0 + start + 12]]
    idx = torch.tensor([seq])
    flat = L.flat_index(idx)
    got = {}
    if flat is not None:
        for f in flat.tolist():
            got.setdefault(f // V, set()).add(f % V)
    for i in range(len(seq)):
        want = brute(seq, i)
        assert got.get(i, set()) == want, (trial, i, seq, len(got.get(i, set())), len(want))
        n_pos += 1
print('brute-force agreement on', n_pos, 'positions; sec', round(time.time() - t0, 1), flush=True)
# apostrophe case constructed by hand: "it's" + letters
import tiktoken
meta = json.load(open(SUB + '/tokenizer/tokenizer.json'))
enc = tiktoken.Encoding(name=meta['name'], pat_str=meta['pattern'], mergeable_ranks=toks, special_tokens=meta['special_tokens'])
for text in ("it'supper time don'tell we'llama", "etxean eta kalean", "x'LLama"):
    ids = [BOS] + enc.encode_ordinary(text)
    flat = L.flat_index(torch.tensor([ids]))
    forb = set(flat.tolist()) if flat is not None else set()
    bad = [(i, by_id[ids[i]], by_id[ids[i + 1]]) for i in range(1, len(ids) - 1) if (i * V + ids[i + 1]) in forb]
    print(repr(text), [by_id[t] for t in ids[1:]], 'forbidden actual next:', bad)
    assert not bad


# (2) the scorer's layout over whole development sets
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


for name, tk, of in (('D_S', tok, off), ('D_E', tokE, offE)):
    t0 = time.time()
    hits = positions = entries = scored = 0
    for T in (2048, 3072):
        for d in range(0, len(of) - 1, 3):
            s0, n = int(of[d]), int(of[d + 1] - of[d])
            for a, Lw, sf in windows(n, T):
                seg = torch.from_numpy(np.asarray(tk[s0 + a:s0 + a + Lw + 1], dtype=np.int64))
                x, y = seg[:Lw][None], seg[1:Lw + 1]
                flat = L.flat_index(x)
                positions += Lw
                scored += Lw - sf
                if flat is None:
                    continue
                entries += flat.numel()
                tf = torch.arange(Lw) * V + y
                hits += int(torch.isin(tf, flat).sum())
    print(name, {'positions': positions, 'scored': scored, 'forbidden_entries_per_position': round(entries / positions, 1),
                 'actual_next_forbidden': hits, 'sec': round(time.time() - t0, 1)}, flush=True)
    assert hits == 0
print('ALL OK')
