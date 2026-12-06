"""Tokenizer-legality mask: a fixed table read at the input tokens.

The tokenizer (tiktoken BPE) cuts text into regex pieces and, inside a piece, repeatedly merges the adjacent pair of
parts with the lowest rank until no adjacent pair is a vocabulary entry. No merge ever crosses a boundary between two
final tokens, so the merges made inside two neighbouring final tokens a, b of a piece are exactly the merges the same
procedure makes on bytes(a) + bytes(b) alone. Token b can therefore follow token a inside a piece only if encoding
bytes(a) + bytes(b) as one piece gives [a, b] (the simplest failure: bytes(a) + bytes(b) is itself a vocabulary
entry). legality_table.npz lists, for every token a that ends with a Latin letter and every token b that starts with
one, whether that fails. It is computed from the vocabulary file alone (train/selection/legality/build_reenc.py and
make_table.py); no text is involved.

Two neighbouring letters are always in the same piece except right after a contraction piece ('s 'd 'm 't 'll 've
're, any case), so the table is applied only where no ASCII apostrophe occurs in the three most recent tokens
(tokens before the start of the window count as apostrophes, unless the window starts at <|bos|>). The logits of
the tokens that cannot follow are lowered by a constant. Nothing depends on the text being scored beyond the input
tokens of the same forward pass, and nothing is kept between calls.
"""
import base64
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

PENALTY = 30.0
STEP = 2048          # positions handled at a time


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


def token_classes(tok_dir):
    """(ends with a Latin letter, starts with a Latin letter, contains an ASCII apostrophe) per token id; bos id."""
    tok_dir = Path(tok_dir)
    meta = json.load(open(tok_dir / "tokenizer.json"))
    V = int(meta["vocab_size"])
    ends, starts, apos = (np.zeros(V, dtype=bool) for _ in range(3))
    raw = open(tok_dir / "tokenizer.tiktoken", "rb").read()
    for line in raw.splitlines():
        k, v = line.split()
        b, i = base64.b64decode(k), int(v)
        ends[i] = _latin_letter(_char(b, True))
        starts[i] = _latin_letter(_char(b, False))
        apos[i] = b"'" in b
    return ends, starts, apos, int(meta["bos_id"]), hashlib.sha256(raw).digest()


class Legality:
    def __init__(self, tok_dir, table=None, penalty=PENALTY):
        table = Path(table) if table is not None else Path(__file__).resolve().parent / "legality_table.npz"
        ends, starts, apos, bos, digest = token_classes(tok_dir)
        z = np.load(table)
        assert bytes(z["vocab_sha256"].tobytes()) == digest, "legality_table.npz belongs to another vocabulary"
        rows, cols, bits = z["rows"].astype(np.int64), z["cols"].astype(np.int64), np.ascontiguousarray(z["bits"])
        assert np.array_equal(np.sort(rows), np.nonzero(ends)[0]) and np.array_equal(np.sort(cols), np.nonzero(starts)[0])
        assert bits.shape == (len(rows), (len(cols) + 7) // 8) and bits.dtype == np.uint8
        V = len(ends)
        assert V % 8 == 0
        self.penalty = float(penalty)
        self.vocab = V
        self.bos = bos
        self.pairs = int(z["forbidden_pairs"])
        row_index = np.zeros(V, dtype=np.int64)          # 0 = the token has no row (it does not end with a Latin letter)
        row_index[rows] = 1 + np.arange(len(rows))
        self._cpu = (torch.from_numpy(bits), torch.from_numpy(cols), torch.from_numpy(row_index), torch.from_numpy(apos))
        self._on = {}

    @torch.no_grad()
    def _tables(self, device):
        key = str(device)
        if key not in self._on:
            bits, cols, row_index, apos = (x.to(device) for x in self._cpu)
            V, R = self.vocab, bits.size(0)
            weights = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=device)
            full = torch.zeros((R + 1, V // 8), dtype=torch.uint8, device=device)     # row 0: nothing forbidden
            for s in range(0, R, 4096):                                             # packed over cols -> packed over token ids
                part = bits[s:s + 4096]
                n = part.size(0)
                small = torch.bitwise_and(part.unsqueeze(-1), weights).ne(0).reshape(n, -1)[:, :cols.numel()]
                wide = torch.zeros((n, V), dtype=torch.bool, device=device)
                wide[:, cols] = small
                full[1 + s:1 + s + n] = (wide.view(n, V // 8, 8) * weights).sum(-1).to(torch.uint8)
            self._on[key] = (full, row_index, apos, weights)
        return self._on[key]

    @torch.no_grad()
    def rows_for(self, idx):
        """Row of the table (0 = none) for every position of idx (B, T), flattened to (B*T,)."""
        _, row_index, apos, _ = self._tables(idx.device)
        ap = apos[idx]
        p1 = torch.ones_like(ap)                 # previous token has an apostrophe (unknown before the window: yes)
        p1[:, 1:] = ap[:, :-1]
        b1 = torch.zeros_like(ap)                # previous token is <|bos|>: nothing precedes it
        b1[:, 1:] = (idx == self.bos)[:, :-1]
        p2 = torch.ones_like(ap)
        p2[:, 2:] = ap[:, :-2]
        near = ap | p1 | (p2 & ~b1)
        return row_index[idx].masked_fill(near, 0).reshape(-1)

    def _unpack(self, full, weights, r):
        part = full[r]
        return torch.bitwise_and(part.unsqueeze(-1), weights).ne(0).view(part.size(0), self.vocab)

    @torch.no_grad()
    def mask(self, idx):
        """bool (B*T, vocab), True where the token cannot follow the input token of that position; None if nowhere."""
        full, _, _, weights = self._tables(idx.device)
        r = self.rows_for(idx)
        if not bool((r > 0).any()):
            return None
        out = torch.empty((r.numel(), self.vocab), dtype=torch.bool, device=idx.device)
        for s in range(0, r.numel(), STEP):
            out[s:s + STEP] = self._unpack(full, weights, r[s:s + STEP])
        return out

    @torch.no_grad()
    def apply_(self, logits, idx, mask=None):
        """Lower, in place, the logits (B, T, vocab) of the tokens that cannot follow each input token."""
        assert logits.size(-1) == self.vocab
        flat = logits.view(-1, self.vocab)
        if mask is not None:
            flat.add_(mask, alpha=-self.penalty)
            return logits
        full, _, _, weights = self._tables(idx.device)
        r = self.rows_for(idx)
        if bool((r > 0).any()):
            for s in range(0, r.numel(), STEP):
                flat[s:s + STEP].add_(self._unpack(full, weights, r[s:s + STEP]), alpha=-self.penalty)
        return logits
