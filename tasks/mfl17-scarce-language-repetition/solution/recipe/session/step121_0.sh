cat > /app/submission/legality.py <<'EOF'
"""Tokenizer-legality mask: a fixed table read at the input tokens.

The tokenizer (tiktoken BPE, ./tokenizer) cuts text into pieces with a regular expression and merges bytes inside a
piece until no two adjacent parts concatenate to a vocabulary entry. So inside one piece token b can never follow
token a when bytes(a) + bytes(b) is itself a vocabulary entry: the tokenizer would have produced another split. For
such (a, b) the logit of b is lowered by a constant (PENALTY).

The rule is applied only where a and b are certain to lie in the same piece: a ends with a complete Latin letter and
b starts with one (both are then inside one \\p{L}+ run of the split pattern), and none of the three most recent
tokens contains an apostrophe (the only pieces that end between two letters are the contractions 's 'd 'm 't 'll
've 're, at most three tokens long). Tokens before the start of the window are unknown and treated as apostrophes.

The table is computed from the vocabulary file alone. It uses no text, no training data and nothing from the
document being scored other than the last three input tokens at each position; it holds no state between calls.
"""
import base64
import json
from pathlib import Path

import torch

PENALTY = 30.0


def _incomplete_tail(b):
    """True if the byte string ends inside a UTF-8 character."""
    n = len(b)
    i = n - 1
    while i >= 0 and (b[i] & 0xC0) == 0x80 and n - i < 4:
        i -= 1
    if i < 0 or (b[i] & 0xC0) == 0x80:
        return False
    lead = b[i]
    need = 1 if lead < 0x80 else 2 if (lead & 0xE0) == 0xC0 else 3 if (lead & 0xF0) == 0xE0 else 4 if (lead & 0xF8) == 0xF0 else 1
    return (n - i) < need


def _char(b, last):
    """The last (or first) complete character of a byte string, or None."""
    if last and _incomplete_tail(b):
        return None
    for k in range(1, min(4, len(b)) + 1):
        try:
            s = (b[-k:] if last else b[:k]).decode("utf-8")
        except UnicodeDecodeError:
            continue
        if len(s) == 1:
            return s
    return None


def _latin_letter(ch):
    return ch is not None and ch.isalpha() and ord(ch) < 0x250


def build_tables(tok_dir):
    tok_dir = Path(tok_dir)
    meta = json.load(open(tok_dir / "tokenizer.json"))
    V = int(meta["vocab_size"])
    toks = {}
    for line in open(tok_dir / "tokenizer.tiktoken"):
        k, v = line.split()
        toks[base64.b64decode(k)] = int(v)
    ends = [False] * V
    starts = [False] * V
    apos = torch.zeros(V, dtype=torch.bool)
    for b, i in toks.items():
        ends[i] = _latin_letter(_char(b, True))
        starts[i] = _latin_letter(_char(b, False))
        apos[i] = b"'" in b
    pairs = set()
    for t in toks:
        for k in range(1, len(t)):
            a, b = toks.get(t[:k]), toks.get(t[k:])
            if a is not None and b is not None and ends[a] and starts[b]:
                pairs.add((a, b))
    pairs = sorted(pairs)
    a = torch.tensor([p[0] for p in pairs], dtype=torch.long)
    nxt = torch.tensor([p[1] for p in pairs], dtype=torch.long)
    count = torch.bincount(a, minlength=V)
    start = torch.cumsum(count, 0) - count
    return {"start": start, "count": count, "next": nxt, "apostrophe": apos, "bos": int(meta["bos_id"]), "vocab": V}


class Legality:
    def __init__(self, tok_dir, penalty=PENALTY):
        t = build_tables(tok_dir)
        self.penalty = float(penalty)
        self.vocab = t["vocab"]
        self.bos = t["bos"]
        self.pairs = int(t["next"].numel())
        self._cpu = (t["start"], t["count"], t["next"], t["apostrophe"])
        self._on = {}

    def _tables(self, device):
        key = str(device)
        if key not in self._on:
            self._on[key] = tuple(x.to(device) for x in self._cpu)
        return self._on[key]

    @torch.no_grad()
    def flat_index(self, idx):
        """Indices into logits.view(-1) (logits of shape (B, T, vocab)) of the next tokens that cannot follow."""
        start, count, nxt, apos = self._tables(idx.device)
        ap = apos[idx]
        p1 = torch.ones_like(ap)                 # the previous token has an apostrophe (unknown before the window: yes)
        p1[:, 1:] = ap[:, :-1]
        b1 = torch.zeros_like(ap)                # the previous token is <|bos|>: nothing precedes it
        b1[:, 1:] = (idx == self.bos)[:, :-1]
        p2 = torch.ones_like(ap)
        p2[:, 2:] = ap[:, :-2]
        near = ap | p1 | (p2 & ~b1)
        a = idx.reshape(-1)
        c = count[a].masked_fill(near.reshape(-1), 0)
        total = int(c.sum())
        if total == 0:
            return None
        rows = torch.repeat_interleave(torch.arange(a.numel(), device=idx.device), c)
        first = torch.cumsum(c, 0) - c
        k = torch.arange(total, device=idx.device) - first[rows]
        return rows * self.vocab + nxt[start[a[rows]] + k]

    @torch.no_grad()
    def apply_(self, logits, idx, flat=None):
        """Lower, in place, the logits (B, T, vocab) of the tokens that cannot follow each input token."""
        assert logits.size(-1) == self.vocab
        if flat is None:
            flat = self.flat_index(idx)
        if flat is not None:
            v = logits.view(-1)
            v[flat] = v[flat] - self.penalty
        return logits
EOF
cd /app/submission && python3 - <<'EOF'
import sys, time
sys.dont_write_bytecode = True
import numpy as np, torch
t0 = time.time()
import legality
L = legality.Legality('/app/submission/tokenizer')
print('build sec', round(time.time() - t0, 2), 'pairs', L.pairs)
# compare with the independently built table
pl = np.load('/app/runs/legal/pairs_letter.npy')
st, cnt, nxt, ap = L._cpu
a = torch.repeat_interleave(torch.arange(65536), cnt)
mine = set(zip(a.tolist(), nxt.tolist()))
ref = set(map(tuple, pl.tolist()))
print('same pairs as build_pairs.py:', mine == ref, len(mine), len(ref))
print('apostrophe tokens', int(ap.sum()), 'equal', bool((ap.numpy() == np.load('/app/runs/legal/apos.npy')).all()))
EOF
