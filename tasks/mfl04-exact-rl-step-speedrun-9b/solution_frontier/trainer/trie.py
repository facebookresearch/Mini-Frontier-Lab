"""Prefix-trie bookkeeping for a set of token rows (CPU, numpy).

Rows that share a prefix share every activation of that prefix (the model is causal), so a step is computed on the
unique nodes of the rows' prefix trie instead of on every row separately.  This module only does index arithmetic:
which nodes exist, how they are laid out, and which index arrays the three sequence mixers (causal conv, gated delta
rule, attention) need.  No model maths happens here.
"""
import numpy as np

CHUNK = 64  # chunk size of the gated-delta-rule kernels (fixed by FLA)


def lcp_len(a, b):
    n = min(a.shape[0], b.shape[0])
    if n == 0:
        return 0
    ne = a[:n] != b[:n]
    j = int(ne.argmax())
    return j if ne[j] else n


def sort_rows(toks):
    """An order of the rows that puts shared prefixes next to each other, and the LCP of each row with its
    predecessor in that order (lcp[0] = 0).  The LCP of any two rows is the minimum of the LCPs between them."""
    keys = [np.ascontiguousarray(t).tobytes() for t in toks]
    order = sorted(range(len(toks)), key=keys.__getitem__)
    lcp = np.zeros(len(toks), dtype=np.int64)
    for j in range(1, len(order)):
        lcp[j] = lcp_len(toks[order[j - 1]], toks[order[j]])
    return np.asarray(order, dtype=np.int64), lcp


def sub_lcp(lcp, idx):
    """LCP array of the sub-sequence idx (ascending positions in the sorted order)."""
    out = np.zeros(len(idx), dtype=np.int64)
    if len(idx) > 1:
        out[1:] = np.minimum.reduceat(lcp[:idx[-1] + 1], idx[:-1] + 1)
    return out


def segment_costs(L, lcp, alpha, beta):
    """Per-row cost terms of a contiguous run of sorted rows: a run [x, y) costs full[x] + sum(inc[x+1:y]) where a
    node at depth d costs alpha + beta * d (beta weighs the attention pairs)."""
    L = L.astype(np.float64)
    l = lcp.astype(np.float64)
    full = alpha * L + beta * 0.5 * L * L
    inc = alpha * (L - l) + beta * 0.5 * (L * L - l * l)
    return full, inc


class Trie:
    """Unique nodes of the prefix trie of `toks` (given in sorted order with their LCP array), laid out as chains.

    A chain is a run of nodes along one row (long-path decomposition: at every branching the longest row keeps the
    chain), chains are ordered by level, so a chain's ancestors always come before it.  Node ids are positions in
    this layout.
      tok, depth        [n]   token id and position in the row of every node
      c_start, c_len, c_d0, c_par, c_lev   per chain: first node id, length, depth of the first node, parent chain
      path, p_off       concatenated root-to-end node ids of every chain (chain c: path[p_off[c]:p_off[c+1]],
                        indexed by depth)
      row_chain, L      per row: the chain that holds its last node, and its length; node of (row, pos) is
                        path[p_off[row_chain] + pos]
    """

    def __init__(self, toks, lcp):
        R = len(toks)
        L = np.asarray([len(t) for t in toks], dtype=np.int64)
        c_row, c_d0, c_len, c_par, c_lev = [], [], [], [], []
        row_chain = np.full(R, -1, dtype=np.int64)
        queue, qi = [(0, R, 0, -1)], 0
        while qi < len(queue):
            lo, hi, d0, par = queue[qi]
            qi += 1
            r = lo + int(np.argmax(L[lo:hi]))
            if L[r] > d0:
                c = len(c_row)
                c_row.append(r)
                c_d0.append(d0)
                c_len.append(int(L[r]) - d0)
                c_par.append(par)
                c_lev.append(0 if par < 0 else c_lev[par] + 1)
            else:
                c = par
            row_chain[r] = c
            for a, b, m in ((lo, r, np.minimum.accumulate(lcp[lo + 1:r + 1][::-1])[::-1]),
                            (r + 1, hi, np.minimum.accumulate(lcp[r + 1:hi]))):
                if b <= a:
                    continue
                # rows a..b-1 leave the chain at depth m; rows that keep sharing more than m stay together
                brk = np.nonzero((m[1:] != m[:-1]) | (lcp[a + 1:b] <= m[1:]))[0] + 1
                starts = np.concatenate([[0], brk]) + a
                ends = np.concatenate([brk, [b - a]]) + a
                for x, y in zip(starts.tolist(), ends.tolist()):
                    bd = int(m[x - a])
                    owner = c if bd > d0 else par
                    if y - x == 1 and L[x] == bd:
                        row_chain[x] = owner  # the row is a prefix of the chain's row
                    else:
                        queue.append((x, y, bd, owner))
        C = len(c_row)
        c_lev = np.asarray(c_lev, dtype=np.int64)
        perm = np.argsort(c_lev, kind="stable")
        inv = np.empty(C, dtype=np.int64)
        inv[perm] = np.arange(C)
        c_row = np.asarray(c_row, dtype=np.int64)[perm]
        self.c_d0 = np.asarray(c_d0, dtype=np.int64)[perm]
        self.c_len = np.asarray(c_len, dtype=np.int64)[perm]
        par = np.asarray(c_par, dtype=np.int64)[perm]
        self.c_par = np.where(par >= 0, inv[np.maximum(par, 0)], -1)
        self.c_lev = c_lev[perm]
        self.row_chain = np.where(row_chain >= 0, inv[np.maximum(row_chain, 0)], -1)
        self.L = L
        self.n_chains = C
        self.c_start = np.concatenate([[0], np.cumsum(self.c_len)])[:-1] if C else np.zeros(0, np.int64)
        self.n = int(self.c_len.sum())
        n = self.n
        self.tok = (np.concatenate([toks[r][d:d + l] for r, d, l in zip(c_row.tolist(), self.c_d0.tolist(),
                                                                         self.c_len.tolist())]).astype(np.int64)
                    if C else np.zeros(0, np.int64))
        self.node_chain = np.repeat(np.arange(C), self.c_len)
        self.depth = np.arange(n) - np.repeat(self.c_start - self.c_d0, self.c_len)
        # root-to-end paths
        plen = self.c_d0 + self.c_len
        self.p_off = np.concatenate([[0], np.cumsum(plen)])
        path = np.empty(int(self.p_off[-1]), dtype=np.int64)
        for c in range(C):
            o, d0, p = int(self.p_off[c]), int(self.c_d0[c]), int(self.c_par[c])
            if d0:
                po = int(self.p_off[p])
                path[o:o + d0] = path[po:po + d0]
            path[o + d0:o + d0 + int(self.c_len[c])] = np.arange(self.c_start[c], self.c_start[c] + self.c_len[c])
        self.path = path
        # level boundaries (chain index ranges)
        self.n_levels = int(self.c_lev.max()) + 1 if C else 0
        self.lev_bounds = np.searchsorted(self.c_lev, np.arange(self.n_levels + 1))

    # ------------------------------------------------------------------ per-mixer index arrays
    def row_nodes(self, r, pos):
        return self.path[self.p_off[self.row_chain[r]] + pos]

    def conv_ancestors(self):
        """[3, n] node ids of the ancestors at distance 1, 2, 3 (n = none: a zero row)."""
        n = self.n
        a1 = np.arange(n) - 1
        first = self.c_start
        par_node = np.where(self.c_d0 > 0, self.path[np.minimum(self.p_off[:-1] + self.c_d0 - 1, len(self.path) - 1)], n)
        a1[first] = par_node
        ext = np.concatenate([a1, [n]])
        a2 = ext[a1]
        a3 = ext[a2]
        return np.stack([a1, a2, a3])

    def gdn_layout(self):
        """Kernel layout of the gated delta rule: one sequence per chain, starting at the chunk boundary at or
        before the chain's first node (the up to 63 nodes before it are recomputed from the ancestors), so every
        row sees exactly the 64-token chunks it would see on its own.  The state entering a sequence's first chunk
        is a snapshot taken by the ancestor sequence that owns the previous chunk."""
        C = self.n_chains
        c0 = self.c_d0 // CHUNK
        pre = self.c_d0 - c0 * CHUNK
        T = pre + self.c_len
        cu = np.concatenate([[0], np.cumsum(T)])
        nt = (T + CHUNK - 1) // CHUNK
        ch_off = np.concatenate([[0], np.cumsum(nt)])
        src = np.empty(int(cu[-1]), dtype=np.int64)
        for c in range(C):
            o = int(self.p_off[c])
            src[cu[c]:cu[c + 1]] = self.path[o + int(c0[c]) * CHUNK:o + int(self.c_d0[c] + self.c_len[c])]
        own = np.arange(self.n) + np.repeat(np.cumsum(pre), self.c_len)
        # snapshots: the state entering chunk c0 of the path, taken from the sequence owning node 64*c0 - 1
        need = np.nonzero(c0 > 0)[0]
        h0_slot = np.full(C, -1, dtype=np.int64)
        snap_of_chunk = np.full(int(ch_off[-1]), -1, dtype=np.int64)
        n_snap = 0
        if len(need):
            prov = self.node_chain[self.path[self.p_off[need] + c0[need] * CHUNK - 1]]
            it = c0[need] - c0[prov]
            assert (it >= 1).all() and (it < nt[prov]).all() and (self.c_lev[prov] < self.c_lev[need]).all()
            gchunk = ch_off[prov] + it
            uniq, inv = np.unique(gchunk, return_inverse=True)
            snap_of_chunk[uniq] = np.arange(len(uniq))
            h0_slot[need] = inv
            n_snap = len(uniq)
        chunk_seq = np.repeat(np.arange(C), nt)
        chunk_idx = np.arange(int(ch_off[-1])) - np.repeat(ch_off[:-1], nt)
        return dict(src=src, own=own, cu=cu, ch_off=ch_off, h0_slot=h0_slot, snap_of_chunk=snap_of_chunk,
                    n_snap=n_snap, chunk_indices=np.stack([chunk_seq, chunk_idx], 1), identity=bool(pre.sum() == 0))
