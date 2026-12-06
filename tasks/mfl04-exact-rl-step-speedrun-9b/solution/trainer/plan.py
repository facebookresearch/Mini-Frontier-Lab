"""Planning of an optimizer step: which rows are computed together on which rank, and the device-side index arrays
of one such sub-batch. Pure bookkeeping; every rank derives the same plan from the same rows."""
import collections
import types

import numpy as np
import torch

import fused
import tree_attn
from chunk_delta import GdnPlan
from trie import Trie, segment_costs, sort_rows

ATTN_SLOTS = 100_000  # keys per flash-attn call (bounds the transient memory of a call: about 26 KB per key)
PIECES_PER_BIN = (0.7, 2.0)  # planner: the pieces of the start packings are at most 1 / 0.7 and 1 / 2 of a mean bin
WASTE = 2.0  # planner: weight of recomputed prefixes against bin balance in a start packing
LEVELS = (4.0, 16.0)  # planner: the pieces of the local searches that follow, at most 1 / 4 and 1 / 16 of a mean bin
MOVES = 400  # planner: bound on the moves of one local search


def _dp_pieces(full_c, cs_c, full_t, cs_t, limit_c, cap_t):
    """Cut the sorted rows into contiguous pieces of cost <= limit_c and <= cap_t unique tokens (a single row may
    exceed both) so that the summed cost of the pieces is minimal: cuts go where rows share the least.
    Returns the cut positions [0, ..., R]."""
    R = len(full_c)
    f = [0.0] * (R + 1)
    g = [0.0] * R
    prev = [0] * (R + 1)
    dq, lo = collections.deque(), 0
    for j in range(1, R + 1):
        i = j - 1
        gi = f[i] + full_c[i] - cs_c[j]
        while dq and g[dq[-1]] >= gi:
            dq.pop()
        dq.append(i)
        g[i] = gi
        cj, tj = cs_c[j], cs_t[j]
        while lo < i and (full_c[lo] + cj - cs_c[lo + 1] > limit_c or full_t[lo] + tj - cs_t[lo + 1] > cap_t):
            lo += 1
        while dq[0] < lo:
            dq.popleft()
        prev[j] = dq[0]
        f[j] = cj + g[dq[0]]
    cuts = [R]
    while cuts[-1] > 0:
        cuts.append(prev[cuts[-1]])
    return cuts[::-1]


class _Rows:
    """The sorted rows of a step as the planner sees them: cost terms and LCP queries."""

    def __init__(self, lcp, full_c, inc_c, full_t, inc_t, beta, kappa):
        R = self.R = len(lcp)
        self.full_c, self.full_t = full_c, full_t
        self.cs_c = np.concatenate([[0.0], np.cumsum(inc_c)])
        self.cs_t = np.concatenate([[0.0], np.cumsum(inc_t)])
        self.beta, self.kappa = beta, kappa
        # LCP of the sorted rows x < y: min(lcp[x + 1..y]), by a sparse table. Row -1 and row R stand for "no row"
        # (they share nothing with any row: lcp[0] = lcp[R] = 0).
        levels = (R + 1).bit_length()
        table = np.zeros((levels, R + 1), dtype=np.int64)
        table[0, :R] = lcp
        self.log2 = np.zeros(R + 2, dtype=np.int64)
        for k in range(1, levels):
            h = 1 << (k - 1)
            table[k, :R + 1 - h] = np.minimum(table[k - 1, :R + 1 - h], table[k - 1, h:])
            self.log2[1 << k:] = k
        self.table = table.ravel()

    def run(self, x, y):
        """Cost and unique tokens of the rows [x, y) computed together."""
        return (self.full_c[x] + self.cs_c[y] - self.cs_c[x + 1], self.full_t[x] + self.cs_t[y] - self.cs_t[x + 1])


def plan_bins(toks, world, cap_tokens, beta, kappa=0.0, sorted_rows=None):
    """Which rows are computed together. The rows are sorted so that shared prefixes are adjacent; the sorted list
    is cut into contiguous pieces where rows share the least, and the pieces are packed into world * n_rounds bins
    of about equal cost and at most cap_tokens unique tokens (the memory bound; a longer single row is a bin of its
    own): greedy starts on coarse pieces (whole subtrees, where the rows of a step allow it), each followed by
    local searches on finer and finer pieces. The cost of a bin is the sum over its trie nodes of
    1 + beta * depth (attention grows with the depth), plus kappa per key of an attention call (every branch of
    the trie gathers the keys of its root path); the head is not part of it (the ranks share it evenly, whatever
    their rows are). Bins are sorted by cost so that the ranks of a round have similar loads: rank r computes
    bins[j * world + r] in round j.
    Returns (order, lcp, bins, n_rounds); a bin is an ascending array of positions in the sorted order."""
    order, lcp = sort_rows(toks) if sorted_rows is None else sorted_rows
    R = len(toks)
    L = np.fromiter((len(toks[i]) for i in order), dtype=np.int64, count=R)
    full_c, inc_c = segment_costs(L, lcp, 1.0, beta)
    full_t, inc_t = segment_costs(L, lcp, 1.0, 0.0)
    rows = _Rows(lcp, full_c, inc_c + kappa * lcp, full_t, inc_t, beta, kappa)
    total_c, total_t = (float(x) for x in rows.run(0, R))
    cap = float(cap_tokens)
    lists = [x.tolist() for x in (rows.full_c, rows.cs_c, rows.full_t, rows.cs_t)]
    n_rounds = max(1, int(-(-total_t // (cap * world))))
    while True:
        n_bins = min(world * n_rounds, R)
        pieces = {s: _dp_pieces(*lists, max(total_c / n_bins / s, 1.0), cap) for s in PIECES_PER_BIN + LEVELS}
        import pack_search
        bins=pack_search.evaluate(rows,pieces,world,cap,n_bins,PIECES_PER_BIN,LEVELS,WASTE,MOVES)
        if bins is not None:return order,lcp,bins,-(-len(bins)//world)
        n_rounds+=1

class SubBatch:
    """One bin on the device: the trie of its rows and the index arrays of the mixers, the head and the loss."""

    def __init__(self, rows, lcp, vocab, dev, dummy=False, info=None):
        toks = [np.asarray(r["tokens"]) for r in rows]
        trained = [np.flatnonzero(np.asarray(r["loss_mask"])[1:]) + 1 for r in rows]
        t = Trie([tk[:pos[-1]] for tk, pos in zip(toks, trained)], lcp)  # up to the token before the last trained one
        lt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=dev)  # noqa: E731
        self.dummy = dummy
        self.n = n = t.n
        self.halo=self.owned=None
        if tree_attn.enabled:
            perm,inv,end=tree_attn.preorder(t,lcp)
            order=np.arange(n,dtype=np.int32)
            if info is not None:
                from ownership import Halo
                self.halo=Halo(info,n,dev)
                owner=info[0]
                order=np.concatenate([owner,*info[2]]).astype(np.int32)
                assert len(order)==n
                perm=perm[order];inv[perm]=np.arange(n)
                self.owned=lt(np.arange(len(owner)))
                start=np.searchsorted(owner,order).astype(np.int32)
                stop=np.searchsorted(owner,end[order]).astype(np.int32)
                sparse=tree_attn.Layout(stop,dev,start,len(owner))
                self.owned_attn=types.SimpleNamespace(sparse=sparse,calls=())
            else:sparse=tree_attn.Layout(end,dev)
        else:
            perm=inv=np.arange(n)
            sparse=None
        _,first,tok_index=np.unique(t.tok[perm],return_index=True,return_inverse=True)
        self.first=lt(first)
        self.tok_index=lt(tok_index)
        self.depth = lt(t.depth[perm])
        self.emb = lt(np.searchsorted(vocab, t.tok[perm]))  # the row of every node's token in the step's embedding table
        # The causal convolution follows the node's actual three ancestors.
        # The tiled backward also needs the transpose of edges crossing a tile.
        it32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)  # noqa: E731
        anc = t.conv_ancestors()
        anc = np.append(inv, -1)[anc[:,perm]]
        self.conv=types.SimpleNamespace(a1=it32(anc[0]),a2=it32(anc[1]),a3=it32(anc[2]))
        import conv_edge
        self.conv.tile=conv_edge.graph(anc,it32)
        # gated delta rule
        gl = t.gdn_layout()
        gl["src"] = inv[gl["src"]]
        gl["own"] = gl["own"][perm]
        gl["identity"] = np.array_equal(gl["src"], np.arange(n))
        self.gdn = GdnPlan(gl, dev)
        # attention: consecutive chains grouped into calls of at most ATTN_SLOTS keys
        path = lt(inv[t.path]) if sparse is None else None
        plen = t.c_d0 + t.c_len
        calls, c, C = [], 0, t.n_chains
        it = lambda a: torch.as_tensor(np.concatenate([[0], np.cumsum(a)]), dtype=torch.int32, device=dev)  # noqa: E731
        while c < C:
            e, tot = c + 1, int(plen[c])
            while e < C and tot + int(plen[e]) <= ATTN_SLOTS:
                tot += int(plen[e])
                e += 1
            if sparse is not None:
                calls.append(types.SimpleNamespace(q0=int(t.c_start[c]),q1=int(t.c_start[e-1]+t.c_len[e-1]),n_k=tot))
                c=e
                continue
            idx = None if (e == c + 1 and t.c_d0[c] == 0) else path[int(t.p_off[c]):int(t.p_off[e])]
            calls.append(types.SimpleNamespace(
                q0=int(t.c_start[c]), q1=int(t.c_start[e - 1] + t.c_len[e - 1]), n_k=tot,
                idx=idx, seg=None if idx is None or sparse is not None else fused.seg_plan(idx),  # seg: the gathered keys by node
                cu_q=it(t.c_len[c:e]), cu_k=it(plen[c:e]),
                max_q=int(t.c_len[c:e].max()), max_k=int(plen[c:e].max())))
            c = e
        self.attn = types.SimpleNamespace(calls=calls, sparse=sparse,pairs=int(t.depth.sum())+n)
        # head and loss: one entry per trained token of every row
        src, tgt, old, adv, self.counts = [], [], [], [], []
        for r, row in enumerate(rows):
            pos = trained[r]
            src.append(inv[t.path[t.p_off[t.row_chain[r]] + pos - 1]])
            tgt.append(toks[r][pos])
            old.append(np.asarray(row["old_logprobs"], dtype=np.float32)[pos])
            adv.append(np.full(len(pos), float(row["advantage"]), dtype=np.float32))
            self.counts.append(len(pos))
        src=np.concatenate(src)
        self.readout=None
        if sparse is not None:
            idx,src=np.unique(order[src],return_inverse=True)
            start=np.searchsorted(idx,order).astype(np.int32)
            stop=np.searchsorted(idx,end[order]).astype(np.int32)
            selected=tree_attn.Layout(stop,dev,start,len(idx))
            inverse=np.empty_like(order);inverse[order]=np.arange(n)
            idx=inverse[idx]
            self.readout=lt(idx)
            self.last_attn=types.SimpleNamespace(sparse=selected,calls=calls)
        self.head_src, self.head_tgt = lt(src), lt(np.concatenate(tgt))
        self.old = torch.as_tensor(np.concatenate(old), dtype=torch.float32, device=dev)
        self.adv = torch.as_tensor(np.concatenate(adv), dtype=torch.float32, device=dev)
