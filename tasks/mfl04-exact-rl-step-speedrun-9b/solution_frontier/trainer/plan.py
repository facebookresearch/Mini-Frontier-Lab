"""Planning of an optimizer step: which rows are computed together on which rank, and the device-side index arrays
of one such sub-batch. Pure bookkeeping; every rank derives the same plan from the same rows."""
import collections
import types

import numpy as np
import torch

import fused
from gdn_trie import GdnPlan
from trie import Trie, segment_costs, sort_rows

ATTN_SLOTS = 100_000  # keys per flash-attn call (bounds the transient memory of a call: about 26 KB per key)
PIECES_PER_BIN = (0.7, 2.0)  # planner: the pieces of the start packings are at most 1 / 0.7 and 1 / 2 of a mean bin
WASTE = 2.0  # planner: weight of recomputed prefixes against bin balance in a start packing
LEVELS = (4.0, 16.0)  # planner: the pieces of the local searches that follow, at most 1 / 4 and 1 / 16 of a mean bin
SWAP_TRIES = 3  # planner: exchanges of a local search that may fail in a row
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

    def shared(self, x, y):
        """Cost and unique tokens that the sorted rows x < y have in common."""
        k = self.log2[y - x]
        base = k * (self.R + 1)
        d = np.minimum(self.table[base + x + 1], self.table[base + y + 1 - (1 << k)]).astype(np.float64)
        return d * (1.0 - self.kappa) + self.beta * 0.5 * d * d, d


class _Packing:
    """Bins of pieces (contiguous runs of the sorted rows, cut at `cuts`). The rows of a bin share their common
    prefixes, so what a piece costs depends on its neighbours in the bin: add_c[p, b] and add_t[p, b] are the cost
    and the unique tokens that piece p adds to bin b (for a piece of b: what it accounts for there)."""

    def __init__(self, rows, cuts, n_bins, owner=None):
        self.rows, self.cuts = rows, np.asarray(cuts, dtype=np.int64)
        P = self.P = len(cuts) - 1
        self.first = np.append(self.cuts[:-1], rows.R)  # entry P: no piece
        self.last = np.append(self.cuts[1:] - 1, -1)
        self.piece_c, self.piece_t = rows.run(self.cuts[:-1], self.cuts[1:])
        self.owner = np.full(P, -1, dtype=np.int64) if owner is None else owner
        self.members = [np.append(np.nonzero(self.owner == b)[0], P) for b in range(n_bins)]  # sorted, then P
        self.load_c, self.load_t = np.zeros(n_bins), np.zeros(n_bins)
        self.add_c, self.add_t = np.empty((P, n_bins)), np.empty((P, n_bins))
        for b, m in enumerate(self.members):
            self._update(b, 0, P)
            sc, st = rows.shared(self.last[m[:-2]], self.first[m[1:-1]])
            self.load_c[b] = self.piece_c[m[:-1]].sum() - sc.sum()
            self.load_t[b] = self.piece_t[m[:-1]].sum() - st.sum()

    def _update(self, b, lo, hi):
        """Recompute add_c[lo:hi, b] and add_t[lo:hi, b]."""
        m = self.members[b]
        p = np.arange(lo, hi)
        pos = np.searchsorted(m, p)
        left, right = m[pos - 1], m[pos + (m[pos] == p)]  # the neighbours of p in the bin (P: none)
        x, y = self.last[left], self.first[right]
        n = hi - lo
        sc, st = self.rows.shared(np.concatenate([x, self.last[lo:hi], x]), np.concatenate([self.first[lo:hi], y, y]))
        self.add_c[lo:hi, b] = self.piece_c[lo:hi] - sc[:n] - sc[n:2 * n] + sc[2 * n:]
        self.add_t[lo:hi, b] = self.piece_t[lo:hi] - st[:n] - st[n:2 * n] + st[2 * n:]

    def move(self, p, b):
        """Put piece p into bin b, taking it out of the bin it is in. The pieces between the neighbours of p in a
        bin are those whose own neighbours there change."""
        a = self.owner[p]
        if a >= 0:
            self.load_c[a] -= self.add_c[p, a]
            self.load_t[a] -= self.add_t[p, a]
            m = self.members[a]
            k = int(np.searchsorted(m, p))
            span = (int(m[k - 1]) if k else 0), min(int(m[k + 1]) + 1, self.P)
            self.members[a] = np.concatenate([m[:k], m[k + 1:]])
            self._update(a, *span)
        self.load_c[b] += self.add_c[p, b]
        self.load_t[b] += self.add_t[p, b]
        m = self.members[b]
        k = int(np.searchsorted(m, p))
        span = (int(m[k - 1]) if k else 0), min(int(m[k]) + 1, self.P)
        self.members[b] = np.concatenate([m[:k], [p], m[k:]])
        self.owner[p] = b
        self._update(b, *span)

    def refined(self, cuts):
        """The same bins on the finer pieces cut at self.cuts + cuts."""
        cuts = np.union1d(self.cuts, cuts)
        owner = self.owner[np.searchsorted(self.cuts, cuts[:-1], side="right") - 1]
        return _Packing(self.rows, cuts, len(self.members), owner)

    def pack(self, cap_t, waste):
        """Greedy start: the pieces, largest first, go where the bin load after adding the piece, plus `waste`
        times the cost it adds, is smallest. False if a bin would exceed cap_t unique tokens."""
        for p in np.argsort(-self.piece_c, kind="stable"):
            score = self.load_c + (1.0 + waste) * self.add_c[p]
            fits = (self.load_t + self.add_t[p] <= cap_t) | (self.load_t == 0)
            if not fits.any():
                return False
            self.move(p, int(np.argmin(np.where(fits, score, np.inf))))
        return True

    def improve(self, cap_t, world, moves):
        """Local search, as long as the summed round maxima (then the summed squared loads) decrease: move one
        piece out of the largest bin of a round into another bin; failing that, move a piece between any two bins
        without raising a round maximum; failing that, exchange a piece of the largest bin of a round for a piece
        of another bin. Returns the summed round maxima."""
        K = len(self.members)
        pad = np.full(-(-K // world) * world - K, -np.inf)
        ld, lt = self.load_c, self.load_t
        bins, pieces = np.arange(K), np.arange(self.P)
        tried = set()
        for _ in range(moves):
            srt = np.argsort(-ld, kind="stable")
            rnd = np.empty(K, dtype=np.int64)
            rnd[srt] = bins // world
            top = np.concatenate([ld[srt], pad]).reshape(-1, world)  # [round, rank], descending
            t1 = top[:, 0]
            t2 = top[:, 1] if world > 1 else np.full(len(top), -np.inf)
            t3 = top[:, 2] if world > 2 else np.full(len(top), -np.inf)
            second = np.zeros(K, dtype=bool)
            second[srt[1::world]] = True

            def best(r, a, la, lb, b, ok):
                # change of the summed round maxima with the rounds as they are (re-sorting can only lower it)
                same = np.maximum(np.maximum(la, lb), np.where(second[b], t3[r], t2[r])) - t1[r]
                other = np.maximum(la, t2[r]) - t1[r] + np.maximum(lb - t1[rnd[b]], 0.0)
                df = np.where(rnd[b] == r, same, other)
                sq = la * la + lb * lb - ld[a] ** 2 - ld[b] ** 2
                ok = ok & ((df < -1e-6) | ((df <= 1e-6) & (sq < -1e-6)))
                if not ok.any():
                    return None
                df = np.where(ok, df, np.inf)
                i = int(np.argmin(np.where(df <= df.min(), sq, np.inf)))
                return float(df.flat[i]), float(sq.flat[i]), i

            move = None
            for r in range(len(top)):
                a = srt[r * world]
                pa = self.members[a][:-1]
                if len(pa) < 2:
                    continue
                la = (ld[a] - self.add_c[pa, a])[:, None]
                lb = ld[None, :] + self.add_c[pa]
                cand = best(r, a, la, lb, bins, (lt[None, :] + self.add_t[pa] <= cap_t) & (bins != a))
                if cand is not None and (move is None or cand[:2] < move[:2]):
                    move = (cand[0], cand[1], int(pa[cand[2] // K]), cand[2] % K)
            if move is None:
                # no bin at the top of a round can give: even out the others (no round maximum may rise)
                own = self.owner
                la = (ld[own] - self.add_c[pieces, own])[:, None]
                lb = ld[None, :] + self.add_c
                sq = la * la + lb * lb - (ld[own] ** 2)[:, None] - (ld * ld)[None, :]
                ok = (sq < -1e-6) & (lb <= t1[rnd][None, :]) & (lt[None, :] + self.add_t <= cap_t)
                ok[pieces, own] = False
                if ok.any():
                    i = int(np.argmin(np.where(ok, sq, np.inf)))
                    move = (0.0, 0.0, i // K, i % K)
            if move is not None:
                self.move(move[2], move[3])
                tried.clear()
                continue
            swap = None
            for r in range(len(top)):
                a = srt[r * world]
                pa = self.members[a][:-1]
                qs = np.flatnonzero(self.owner != a)
                if len(pa) < 2 or not len(qs):
                    continue
                b = self.owner[qs]
                la = (ld[a] - self.add_c[pa, a])[:, None] + self.add_c[qs, a][None, :]
                lb = (ld[b] - self.add_c[qs, b])[None, :] + self.add_c[pa][:, b]
                ok = ((lt[a] - self.add_t[pa, a])[:, None] + self.add_t[qs, a][None, :] <= cap_t) & (
                    (lt[b] - self.add_t[qs, b])[None, :] + self.add_t[pa][:, b] <= cap_t)
                for p, q in tried:
                    ok[pa == p, qs == q] = False
                cand = best(r, a, la, lb, b, ok)
                if cand is not None and (swap is None or cand[:2] < swap[:2]):
                    swap = (cand[0], cand[1], int(pa[cand[2] // len(qs)]), int(qs[cand[2] % len(qs)]))
            if swap is None:
                break
            # the estimate takes the two pieces as apart in the sorted order: exchange them and see
            p, q = swap[2:]
            a, b = int(self.owner[p]), int(self.owner[q])
            before, tokens = self._objective(world), max(lt[a], lt[b], cap_t)
            self.move(p, b)
            self.move(q, a)
            after = self._objective(world)
            if max(lt[a], lt[b]) <= tokens and (after[0] < before[0] - 1e-6 or (
                    after[0] <= before[0] + 1e-6 and after[1] < before[1] - 1e-6)):
                tried.clear()
            else:
                self.move(q, b)
                self.move(p, a)
                tried.add((p, q))
                if len(tried) >= SWAP_TRIES:
                    break
        return self._objective(world)[0]

    def _objective(self, world):
        """The summed round maxima and the summed squared loads."""
        s = np.sort(self.load_c)[::-1]
        return float(s[::world].sum()), float((s * s).sum())


def plan_bins(toks, world, cap_tokens, beta, kappa=0.0):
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
    order, lcp = sort_rows(toks)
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
        best = None
        for split in PIECES_PER_BIN:
            pk = _Packing(rows, pieces[split], n_bins)
            if pk.pack(cap, WASTE):
                time = pk.improve(cap, world, MOVES)
                for level in LEVELS:
                    if level > split:
                        pk = pk.refined(pieces[level])
                        time = pk.improve(cap, world, MOVES)
                if best is None or time < best[0]:
                    best = (time, pk)
        if best is not None:
            break
        n_rounds += 1
    pk = best[1]
    keep = sorted((b for b in range(n_bins) if len(pk.members[b]) > 1), key=lambda b: (-pk.load_c[b], b))
    bins = [np.concatenate([np.arange(pk.first[p], pk.last[p] + 1) for p in pk.members[b][:-1]]) for b in keep]
    return order, lcp, bins, -(-len(bins) // world)


class SubBatch:
    """One bin on the device: the trie of its rows and the index arrays of the mixers, the head and the loss."""

    def __init__(self, rows, lcp, vocab, dev, dummy=False):
        toks = [np.asarray(r["tokens"]) for r in rows]
        trained = [np.flatnonzero(np.asarray(r["loss_mask"])[1:]) + 1 for r in rows]
        t = Trie([tk[:pos[-1]] for tk, pos in zip(toks, trained)], lcp)  # up to the token before the last trained one
        lt = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.long, device=dev)  # noqa: E731
        self.dummy = dummy
        self.n = n = t.n
        self.depth = lt(t.depth)
        self.emb = lt(np.searchsorted(vocab, t.tok))  # the row of every node's token in the step's embedding table
        # causal conv: the window of a node is the node and its three ancestors (-1: none). In backward a node
        # collects from the next three nodes of its chain (rem: how many there are) and, at the few nodes where
        # other chains branch off, from the first nodes of those chains (fix_*: per distance 1..3 the collecting
        # node as a slot of fix_tgt and the contributing node).
        it32 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.int32, device=dev)  # noqa: E731
        anc = t.conv_ancestors()
        anc = np.where(anc == n, -1, anc)
        rem = np.minimum(np.repeat(t.c_start + t.c_len, t.c_len) - 1 - np.arange(n), 3)
        f_node, f_tgt = [[], [], []], [[], [], []]
        for u in range(3):
            nodes = t.c_start[t.c_len > u] + u
            for d in range(u + 1, 4):
                tgt = anc[d - 1][nodes]
                f_node[d - 1].append(nodes[tgt >= 0])
                f_tgt[d - 1].append(tgt[tgt >= 0])
        f_node = [np.concatenate(a).astype(np.int64) for a in f_node]
        f_tgt = [np.concatenate(a).astype(np.int64) for a in f_tgt]
        fix_tgt = np.unique(np.concatenate(f_tgt))
        self.conv = types.SimpleNamespace(
            a1=it32(anc[0]), a2=it32(anc[1]), a3=it32(anc[2]), rem=it32(rem), fix_tgt=lt(fix_tgt),
            fix_node=[lt(a) for a in f_node], fix_slot=[lt(np.searchsorted(fix_tgt, a)) for a in f_tgt])
        # gated delta rule
        self.gdn = GdnPlan(t.gdn_layout(), t.lev_bounds, dev)
        # attention: consecutive chains grouped into calls of at most ATTN_SLOTS keys
        path = lt(t.path)
        plen = t.c_d0 + t.c_len
        calls, c, C = [], 0, t.n_chains
        it = lambda a: torch.as_tensor(np.concatenate([[0], np.cumsum(a)]), dtype=torch.int32, device=dev)  # noqa: E731
        while c < C:
            e, tot = c + 1, int(plen[c])
            while e < C and tot + int(plen[e]) <= ATTN_SLOTS:
                tot += int(plen[e])
                e += 1
            idx = None if (e == c + 1 and t.c_d0[c] == 0) else path[int(t.p_off[c]):int(t.p_off[e])]
            calls.append(types.SimpleNamespace(
                q0=int(t.c_start[c]), q1=int(t.c_start[e - 1] + t.c_len[e - 1]), n_k=tot,
                idx=idx, seg=None if idx is None else fused.seg_plan(idx),  # seg: the gathered keys by node
                cu_q=it(t.c_len[c:e]), cu_k=it(plen[c:e]),
                max_q=int(t.c_len[c:e].max()), max_k=int(plen[c:e].max())))
            c = e
        self.attn = types.SimpleNamespace(calls=calls)
        # head and loss: one entry per trained token of every row
        src, tgt, old, adv, self.counts = [], [], [], [], []
        for r, row in enumerate(rows):
            pos = trained[r]
            src.append(t.path[t.p_off[t.row_chain[r]] + pos - 1])
            tgt.append(toks[r][pos])
            old.append(np.asarray(row["old_logprobs"], dtype=np.float32)[pos])
            adv.append(np.full(len(pos), float(row["advantage"]), dtype=np.float32))
            self.counts.append(len(pos))
        self.head_src, self.head_tgt = lt(np.concatenate(src)), lt(np.concatenate(tgt))
        self.old = torch.as_tensor(np.concatenate(old), dtype=torch.float32, device=dev)
        self.adv = torch.as_tensor(np.concatenate(adv), dtype=torch.float32, device=dev)
