"""Tokenizer-legality pairs: (a, b) such that bytes(a)+bytes(b) is itself a vocabulary token.

tiktoken's BPE merges inside one regex piece until NO adjacent pair of parts concatenates to a vocabulary entry, so
such a pair can never be adjacent inside a piece. It can be adjacent across a piece boundary, so the pairs are kept
only for junctions that are certainly inside one piece:
  mid     a ends inside a UTF-8 character (b must continue that character)
  letter  a ends with a complete Latin letter, b starts with a complete Latin letter  (same \\p{L}+ run), to be applied
          only when no apostrophe is among the previous three tokens (contraction pieces 's 'll ... end a piece)
"""
import base64, json, sys
from pathlib import Path
import numpy as np

TOK = Path(sys.argv[1] if len(sys.argv) > 1 else '/data/tokenizer')
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else '/app/runs/legal')
toks = {}
for line in open(TOK / 'tokenizer.tiktoken'):
    k, v = line.split()
    toks[base64.b64decode(k)] = int(v)
V = 65536
by_id = [None] * V
for b, i in toks.items():
    by_id[i] = b


def tail_incomplete(b):
    """True if the byte string ends inside a UTF-8 character."""
    n = len(b)
    i = n - 1
    while i >= 0 and (b[i] & 0xC0) == 0x80 and n - i < 4:
        i -= 1
    if i < 0:
        return False       # only continuation bytes: it ends a character begun earlier (complete at its end)
    lead = b[i]
    need = 1 if lead < 0x80 else 2 if (lead & 0xE0) == 0xC0 else 3 if (lead & 0xF0) == 0xE0 else 4 if (lead & 0xF8) == 0xF0 else 1
    if (lead & 0xC0) == 0x80:
        return False
    return (n - i) < need


def latin_letter(ch):
    o = ord(ch)
    return ch.isalpha() and (o < 0x250)


def last_char(b):
    """Last complete character of the byte string (None if it ends mid-character or cannot be decoded alone)."""
    if tail_incomplete(b):
        return None
    for k in range(1, 5):
        if k > len(b):
            break
        try:
            s = b[-k:].decode('utf-8')
        except UnicodeDecodeError:
            continue
        if len(s) == 1:
            return s
    return None


def first_char(b):
    for k in range(1, 5):
        if k > len(b):
            break
        try:
            s = b[:k].decode('utf-8')
        except UnicodeDecodeError:
            continue
        if len(s) == 1:
            return s
    return None


mid = np.zeros(V, dtype=bool)
endL = np.zeros(V, dtype=bool)
startL = np.zeros(V, dtype=bool)
apos = np.zeros(V, dtype=bool)
for i, b in enumerate(by_id):
    if b is None:
        continue
    mid[i] = tail_incomplete(b)
    lc, fc = last_char(b), first_char(b)
    endL[i] = lc is not None and latin_letter(lc)
    startL[i] = fc is not None and latin_letter(fc)
    apos[i] = b"'" in b

pairs_mid, pairs_let, pairs_other = [], [], []
for t, tid in toks.items():
    for k in range(1, len(t)):
        a, b = toks.get(t[:k]), toks.get(t[k:])
        if a is None or b is None:
            continue
        if mid[a]:
            pairs_mid.append((a, b))
        elif endL[a] and startL[b]:
            pairs_let.append((a, b))
        else:
            pairs_other.append((a, b))
pm = np.array(sorted(set(pairs_mid)), dtype=np.int64).reshape(-1, 2)
pl = np.array(sorted(set(pairs_let)), dtype=np.int64).reshape(-1, 2)
po = np.array(sorted(set(pairs_other)), dtype=np.int64).reshape(-1, 2)
np.save(OUT / 'pairs_mid.npy', pm)
np.save(OUT / 'pairs_letter.npy', pl)
np.save(OUT / 'pairs_other.npy', po)
np.save(OUT / 'apos.npy', apos)
np.save(OUT / 'mid.npy', mid)
print(json.dumps({'tokens': len(toks), 'mid_tokens': int(mid.sum()), 'end_latin_letter': int(endL.sum()),
                  'start_latin_letter': int(startL.sum()), 'apostrophe_tokens': int(apos.sum()),
                  'pairs_mid': len(pm), 'pairs_letter': len(pl), 'pairs_other': len(po)}))
cnt = np.bincount(pl[:, 0], minlength=V)
top = np.argsort(-cnt)[:12]
print('largest letter sets:', [(by_id[i], int(cnt[i])) for i in top])
