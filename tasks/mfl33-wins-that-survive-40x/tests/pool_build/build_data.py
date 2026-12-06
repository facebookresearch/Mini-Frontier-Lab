#!/usr/bin/env python3
"""Agent-side copy of the pool builder for the pretraining tasks: rebuilds pool shards from the pinned
FineWeb CC-MAIN-2025-18 parquet. Every document gets u = first 8 bytes of sha256(FineWeb `id`) as a big-endian uint64;
pool shards cover equal u ranges of the pool range below (shards 0-1023 = pool_v1; 1024-1749 = extension). Documents
listed in the shipped exclusion list are dropped. Steps: pool (per file: tokenize the block's docs, drop excluded,
sort by u, write pieces) and merge (pieces -> shards + manifest). The grader's held-out construction is not part of
this copy. Token files: llm.c-style .bin, 1,024-byte header (int32[256]: 20240520, 1, n_tokens), uint16 tokens; each
document is BOS (32767) followed by its tokens.
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
import multiprocessing as mp

import numpy as np
import pyarrow.parquet as pq

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import psf_tokenizer as T  # noqa: E402

U64 = 2 ** 64


def _worker_init():
    """Each pool worker uses one Arrow CPU thread and one I/O thread: the pool itself already fills every CPU."""
    import pyarrow as pa
    pa.set_cpu_count(1)
    pa.set_io_thread_count(1)


def _pool(procs, **kw):
    """Spawn-start worker pool. Fork-start workers, forked from this multi-threaded parent and then running tiktoken and
    Arrow thread pools, deadlocked during pre-clock staging on Oct 31 (8 of 160 workers asleep with every thread in futex_wait,
    1 h 45 min without progress)."""
    return mp.get_context("spawn").Pool(procs, initializer=_worker_init, **kw)
RANGES = {"pool": (0.010, 0.560)}
NGRAM = 50
N_SHARDS = 1024        # pool_v1 = shards 0..1023 over u in [0.010, 0.560)
N_SHARDS_MAX = 1750    # extension shards 1024..1749 continue with the same width, up to u = 0.95
MAGIC, VERSION = 20240520, 1
P = 0x9E3779B97F4A7C15  # odd multiplier for the 50-gram rolling hash (mod 2^64)
PINV = pow(P, -1, U64)


def ulim(name):
    lo, hi = RANGES[name]
    return int(lo * U64), min(int(hi * U64), U64 - 1)  # u = 2^64-1 itself is excluded (probability 2^-64)


def h64(s):
    return int.from_bytes(hashlib.sha256(s.encode("utf-8")).digest()[:8], "big")


def write_bin(path, tokens):
    tokens = np.asarray(tokens, dtype=np.uint16)
    header = np.zeros(256, dtype=np.int32)
    header[0], header[1], header[2] = MAGIC, VERSION, len(tokens)
    tmp = path + ".partial"
    with open(tmp, "wb") as f:
        f.write(header.tobytes())
        f.write(tokens.tobytes())
    os.rename(tmp, path)


def read_bin(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == MAGIC and header[1] == VERSION
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------- 50-gram hashing
_PW = [np.ones(0, np.uint64), np.ones(0, np.uint64)]


def _powers(n):
    """P^i and P^-i (mod 2^64) for i < n, cached and grown as needed."""
    if len(_PW[0]) < n:
        m = max(n, 1 << 20, 2 * len(_PW[0]))
        pw = np.full(m, P, dtype=np.uint64)
        ipw = np.full(m, PINV, dtype=np.uint64)
        pw[0] = ipw[0] = 1
        with np.errstate(over="ignore"):
            _PW[0] = np.cumprod(pw, dtype=np.uint64)
            _PW[1] = np.cumprod(ipw, dtype=np.uint64)
    return _PW[0], _PW[1]


def ngram_hashes(stream, n=NGRAM):
    """Hashes of every n-token window of a BOS-separated uint16 stream that contains no BOS."""
    L = len(stream)
    if L < n:
        return np.empty(0, dtype=np.uint64)
    pw, ipw = _powers(L)
    t = stream.astype(np.uint64) + np.uint64(1)
    with np.errstate(over="ignore"):
        A = np.zeros(L + 1, dtype=np.uint64)
        np.cumsum(t * pw[:L], dtype=np.uint64, out=A[1:])
        h = (A[n:] - A[:-n]) * ipw[:L - n + 1]
    bos = np.zeros(L + 1, dtype=np.int64)
    np.cumsum(stream == T.BOS_ID, out=bos[1:])
    ok = (bos[n:] - bos[:-n]) == 0
    return h[ok]


def doc_ngram_hits(docs, lookup):
    """For a list of token arrays (each starting with BOS), True where the doc has any 50-gram in `lookup`."""
    hits = np.zeros(len(docs), dtype=bool)
    i = 0
    while i < len(docs):
        j, tot = i, 0
        while j < len(docs) and (tot < 8_000_000 or j == i):
            tot += len(docs[j])
            j += 1
        stream = np.concatenate(docs[i:j])
        L = len(stream)
        pw, ipw = _powers(L)
        t = stream.astype(np.uint64) + np.uint64(1)
        with np.errstate(over="ignore"):
            A = np.zeros(L + 1, dtype=np.uint64)
            np.cumsum(t * pw[:L], dtype=np.uint64, out=A[1:])
            h = (A[NGRAM:] - A[:-NGRAM]) * ipw[:L - NGRAM + 1] if L >= NGRAM else np.empty(0, np.uint64)
        if len(h):
            bos = np.zeros(L + 1, dtype=np.int64)
            np.cumsum(stream == T.BOS_ID, out=bos[1:])
            ok = (bos[NGRAM:] - bos[:-NGRAM]) == 0
            found = lookup(h) & ok
            if found.any():
                starts = np.cumsum([0] + [len(d) for d in docs[i:j]])
                pos = np.nonzero(found)[0]
                which = np.searchsorted(starts, pos, side="right") - 1
                hits[i + np.unique(which)] = True
        i = j
    return hits


class NgramSet:
    """Exact membership in a sorted uint64 set, with a 2^32-byte map on the low 32 bits as a prefilter."""

    def __init__(self, sorted_path, bytemap_path):
        self.s = np.load(sorted_path, mmap_mode="r")
        self.bm = np.load(bytemap_path, mmap_mode="r")

    def __call__(self, h):
        cand = self.bm[(h & np.uint64(0xFFFFFFFF)).astype(np.int64)].astype(bool)
        out = np.zeros(len(h), dtype=bool)
        if cand.any():
            hc = h[cand]
            k = np.searchsorted(self.s, hc)
            k[k >= len(self.s)] = 0
            out[np.nonzero(cand)[0]] = self.s[k] == hc
        return out


# ---------------------------------------------------------------- steps
def stems(a):
    return sorted(os.path.basename(p)[:-8] for p in glob.glob(os.path.join(a.parquet, "*.parquet")))


def _scan_one(args):
    parquet, work, stem = args
    out = os.path.join(work, "scan", stem + ".npz")
    if os.path.exists(out):
        return stem, 0
    t = pq.read_table(os.path.join(parquet, stem + ".parquet"), columns=["id", "url"])
    u = np.array([h64(x) for x in t.column("id").to_pylist()], dtype=np.uint64)
    urlh = np.array([h64(x) for x in t.column("url").to_pylist()], dtype=np.uint64)
    np.savez(out + ".partial.npz", u=u, urlh=urlh)
    os.rename(out + ".partial.npz", out)
    return stem, len(u)


def cmd_scan(a):
    os.makedirs(os.path.join(a.work, "scan"), exist_ok=True)
    with _pool(a.procs) as pool:
        n = 0
        for stem, k in pool.imap_unordered(_scan_one, [(a.parquet, a.work, s) for s in stems(a)]):
            n += k
    tot = sum(len(np.load(f)["u"]) for f in glob.glob(os.path.join(a.work, "scan", "*.npz")))
    print(json.dumps({"files": len(stems(a)), "docs": tot}))


def _read_rows(parquet, stem, rows, cols=("text",)):
    """Read the given row indices (sorted) of one parquet file, row group by row group."""
    f = pq.ParquetFile(os.path.join(parquet, stem + ".parquet"))
    out = {c: [] for c in cols}
    start = 0
    rows = np.asarray(rows)
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        sel = rows[(rows >= start) & (rows < start + n)] - start
        if len(sel):
            tb = f.read_row_group(g, columns=list(cols)).take(sel)
            for c in cols:
                out[c].extend(tb.column(c).to_pylist())
        start += n
    return out


def _select(work, lo, hi):
    """(u, stem, row) for every doc with lo <= u < hi, sorted by u."""
    us, st, rw = [], [], []
    for f in sorted(glob.glob(os.path.join(work, "scan", "*.npz"))):
        u = np.load(f)["u"]
        r = np.nonzero((u >= np.uint64(lo)) & (u < np.uint64(hi)))[0]
        us.append(u[r]); rw.append(r); st += [os.path.basename(f)[:-4]] * len(r)
    u = np.concatenate(us); rw = np.concatenate(rw); st = np.array(st)
    o = np.argsort(u, kind="stable")
    return u[o], st[o], rw[o]


def _texts_for(a, sel_u, sel_stem, sel_row, cols=("text",)):
    jobs = []
    for s in np.unique(sel_stem):
        m = sel_stem == s
        o = np.argsort(sel_row[m])
        jobs.append((a.parquet, s, sel_row[m][o], sel_u[m][o], cols))
    res = {}
    with _pool(a.procs) as pool:
        for s, us, d in pool.imap_unordered(_read_job, jobs):
            for i, uu in enumerate(us):
                res[int(uu)] = tuple(d[c][i] for c in cols)
    return [res[int(uu)] for uu in sel_u]


def _read_job(job):
    parquet, s, rows, us, cols = job
    return s, us, _read_rows(parquet, s, rows, cols)


GROUP = 32  # shards per piece group: the pool step writes one piece per (file, group); merge turns a group into shards


def shard_edges():
    """Shard k covers [lo + k*w, lo + (k+1)*w) of u with w = pool span / 1024; k < 1024 is pool_v1,
    1024 <= k < 1750 is the extension block (u up to 0.95), built only on request."""
    lo, hi = ulim("pool")
    return [lo + (hi - lo) * k // N_SHARDS for k in range(N_SHARDS_MAX + 1)]


def parse_block(spec):
    a_, b_ = (int(x) for x in spec.split(":"))
    assert 0 <= a_ < b_ <= N_SHARDS_MAX and a_ % GROUP == 0 and (b_ % GROUP == 0 or b_ == N_SHARDS_MAX)
    return a_, b_, f"s{a_:05d}-{b_:05d}"


def _pool_job(job):
    """Tokenize one parquet file's docs in shard block [a, b): drop excluded docs, sort by u, write one piece per group.
    Excluded documents come from the shipped list of excluded u."""
    parquet, work, s, tok_dir, a_, b_, block, excl_path, tree_entry = job
    done = os.path.join(work, "poolfiles", "done", f"{s}.{block}")
    if os.path.exists(done):
        return s, None
    edges = shard_edges()
    lo, hi = edges[a_], edges[b_]
    pq_path = os.path.join(parquet, s + ".parquet")
    downloaded = False
    if not os.path.exists(pq_path):
        import download_parquet
        if os.path.exists(pq_path + ".ok"):  # marker left by an earlier streamed pass whose file was deleted
            os.remove(pq_path + ".ok")
        download_parquet.fetch(tree_entry, parquet)
        downloaded = True
    scan = os.path.join(work, "scan", s + ".npz")
    if os.path.exists(scan):
        u = np.load(scan)["u"]
    else:  # rebuild mode: hash the id column directly
        u = np.array([h64(x) for x in pq.read_table(pq_path, columns=["id"]).column("id").to_pylist()], dtype=np.uint64)
    rows = np.nonzero((u >= np.uint64(lo)) & (u < np.uint64(hi)))[0]
    enc = T.load(tok_dir)
    if excl_path:
        excl_u = np.load(excl_path, mmap_mode="r")
        banned = banned_urls = None
    else:
        raise SystemExit("this copy needs --exclusions (the shipped exclusion list)")
    keep_u, keep_docs, excl = [], [], []
    f = pq.ParquetFile(pq_path)
    start = 0
    for g in range(f.metadata.num_row_groups):
        n = f.metadata.row_group(g).num_rows
        sel = rows[(rows >= start) & (rows < start + n)] - start
        if len(sel):
            uu = u[sel + start]
            if excl_path:
                k = np.searchsorted(excl_u, uu); k[k >= len(excl_u)] = 0
                drop = excl_u[k] == uu
                sel, uu = sel[~drop], uu[~drop]
                excl += [(int(x), 0, 0) for x in u[(rows[(rows >= start) & (rows < start + n)])][drop]]
            tb = f.read_row_group(g, columns=["text", "url"]).take(sel)
            ids = enc.encode_ordinary_batch(tb.column("text").to_pylist(), num_threads=1)
            docs = [np.array([T.BOS_ID] + x, dtype=np.uint16) for x in ids]
            if excl_path:
                keep_u.extend(uu); keep_docs.extend(docs)
            else:
                uh = np.array([h64(x) for x in tb.column("url").to_pylist()], dtype=np.uint64)
                k = np.searchsorted(banned_urls, uh); k[k >= len(banned_urls)] = 0
                url_hit = banned_urls[k] == uh
                ng_hit = doc_ngram_hits(docs, banned)
                for i in range(len(docs)):
                    if url_hit[i] or ng_hit[i]:
                        excl.append((int(uu[i]), 1 if url_hit[i] else 2, len(docs[i])))
                    else:
                        keep_u.append(uu[i]); keep_docs.append(docs[i])
        start += n
    del f
    if downloaded:
        os.remove(pq_path)
        if os.path.exists(pq_path + ".ok"):
            os.remove(pq_path + ".ok")
    keep_u = np.array(keep_u, dtype=np.uint64)
    o = np.argsort(keep_u, kind="stable")
    keep_u = keep_u[o]
    grp = (np.searchsorted(np.array(edges, dtype=np.uint64), keep_u, side="right") - 1) // GROUP
    ntok = 0
    for gi in range(a_ // GROUP, (b_ - 1) // GROUP + 1):
        gdir = os.path.join(work, "poolfiles", f"g{gi:03d}")
        os.makedirs(gdir, exist_ok=True)
        m = np.nonzero(grp == gi)[0]
        lens = np.array([len(keep_docs[o[i]]) for i in m], dtype=np.int64)
        offs = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
        with open(os.path.join(gdir, s + ".tok.partial"), "wb") as fh:
            for i in m:
                fh.write(keep_docs[o[i]].tobytes())
        os.rename(os.path.join(gdir, s + ".tok.partial"), os.path.join(gdir, s + ".tok"))
        np.savez(os.path.join(gdir, s + ".idx.partial.npz"), u=keep_u[m], off=offs)
        os.rename(os.path.join(gdir, s + ".idx.partial.npz"), os.path.join(gdir, s + ".idx.npz"))
        ntok += int(offs[-1])
    ex = np.array(excl, dtype=np.uint64).reshape(-1, 3)
    os.makedirs(os.path.join(work, "poolfiles", "excl"), exist_ok=True)
    np.save(os.path.join(work, "poolfiles", "excl", f"{s}.{block}.npy"), ex)
    open(done, "w").write("ok\n")
    return s, (len(keep_u), ntok, len(ex), int(ex[:, 2].sum()) if len(ex) else 0)


def cmd_pool(a):
    a_, b_, block = parse_block(a.shards)
    os.makedirs(os.path.join(a.work, "poolfiles", "done"), exist_ok=True)
    tok_dir = os.path.join(a.work, "tokenizer")
    tree = {}
    if a.tree:
        tree = {os.path.basename(x["path"])[:-8]: x for x in json.load(open(a.tree)) if x.get("type") == "file"}
    files = sorted(tree) if (a.tree and a.download) else stems(a)
    t0 = time.time()
    tot = [0, 0, 0, 0]
    jobs = [(a.parquet, a.work, s, tok_dir, a_, b_, block, a.exclusions, tree.get(s)) for s in files]
    with _pool(a.procs, maxtasksperchild=4) as pool:
        for k, (s, r) in enumerate(pool.imap_unordered(_pool_job, jobs)):
            if r:
                tot = [x + y for x, y in zip(tot, r)]
            print(f"{k+1} {s} {r} | kept docs {tot[0]} tokens {tot[1]/1e9:.2f}B excluded {tot[2]} ({tot[3]/1e6:.1f}M tok) "
                  f"{time.time()-t0:.0f}s", flush=True)


def _merge_group(job):
    """Write the group's shards one at a time with bounded memory: only the per-file u/offset indexes stay in memory
    (tens of MB); each shard is read as one contiguous range per piece (about one shard of tokens in memory) and
    written in u order straight to disk."""
    work, gi, a_, b_, files, cleanup = job
    edges = shard_edges()
    gdir = os.path.join(work, "poolfiles", f"g{gi:03d}")
    ks = [k for k in range(gi * GROUP, (gi + 1) * GROUP) if a_ <= k < b_]
    out = {}
    pending = [k for k in ks if not os.path.exists(os.path.join(work, "pool", f"pool_v1_{k:05d}.bin"))]
    if pending:
        us, offs = [], []
        for s in files:
            idx = np.load(os.path.join(gdir, s + ".idx.npz"))
            us.append(idx["u"]); offs.append(idx["off"])
        for k in pending:
            lo, hi = np.uint64(edges[k]), np.uint64(edges[k + 1])
            du, df_, di, chunks, base = [], [], [], {}, {}
            for fi, u in enumerate(us):
                i0, i1 = np.searchsorted(u, lo), np.searchsorted(u, hi)
                if i1 > i0:  # a shard's docs are one contiguous range of each file's piece: read just that range
                    du.append(u[i0:i1]); df_.append(np.full(i1 - i0, fi, np.int32)); di.append(np.arange(i0, i1))
                    with open(os.path.join(gdir, files[fi] + ".tok"), "rb") as fh:
                        fh.seek(int(offs[fi][i0]) * 2)
                        chunks[fi] = np.frombuffer(fh.read(int(offs[fi][i1] - offs[fi][i0]) * 2), dtype=np.uint16)
                    base[fi] = int(offs[fi][i0])
            du, df_, di = np.concatenate(du), np.concatenate(df_), np.concatenate(di)
            o = np.argsort(du, kind="stable")
            ntok = int(sum(len(c) for c in chunks.values()))
            path = os.path.join(work, "pool", f"pool_v1_{k:05d}.bin")
            header = np.zeros(256, dtype=np.int32)
            header[0], header[1], header[2] = MAGIC, VERSION, ntok
            h = hashlib.sha256()
            with open(path + ".partial", "wb") as fh:
                fh.write(header.tobytes()); h.update(header.tobytes())
                for j in o:
                    f, i = int(df_[j]), int(di[j])
                    b = chunks[f][offs[f][i] - base[f]:offs[f][i + 1] - base[f]].tobytes()
                    fh.write(b); h.update(b)
            os.rename(path + ".partial", path)
            out[k] = {"docs": int(len(o)), "sha256": h.hexdigest()}
            del chunks
    for k in ks:
        path = os.path.join(work, "pool", f"pool_v1_{k:05d}.bin")
        out.setdefault(k, {})
        out[k].update({"file": os.path.basename(path), "tokens": int(np.fromfile(path, np.int32, 256)[2]),
                       "u_lo": edges[k] / U64, "u_hi": edges[k + 1] / U64})
        if "sha256" not in out[k]:
            out[k]["sha256"] = sha256_file(path)
    if cleanup:
        for s in files:
            for ext in (".tok", ".idx.npz"):
                p_ = os.path.join(gdir, s + ext)
                if os.path.exists(p_):
                    os.remove(p_)
    return gi, out


def cmd_merge(a):
    a_, b_, block = parse_block(a.shards)
    os.makedirs(os.path.join(a.work, "pool"), exist_ok=True)
    if a.tree:
        files = sorted(os.path.basename(x["path"])[:-8] for x in json.load(open(a.tree)) if x.get("type") == "file")
    else:
        files = sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(a.work, "scan", "*.npz")))
    assert len(files) == 300, f"expected 300 parquet files, found {len(files)}"
    missing = [s for s in files if not os.path.exists(os.path.join(a.work, "poolfiles", "done", f"{s}.{block}"))]
    assert not missing, f"pool step incomplete for {len(missing)} files, e.g. {missing[:3]}"
    groups = list(range(a_ // GROUP, (b_ - 1) // GROUP + 1))
    rows = {}
    with _pool(min(a.procs, len(groups)), maxtasksperchild=1) as pool:  # each worker holds well under 1 GB
        for gi, out in pool.imap_unordered(_merge_group, [(a.work, g, a_, b_, files, a.cleanup) for g in groups]):
            rows.update(out)
            print(f"group {gi} done ({len(rows)} shards)", flush=True)
    shards = [rows[k] for k in range(a_, b_)]
    excl = np.concatenate([np.load(os.path.join(a.work, "poolfiles", "excl", f"{s}.{block}.npy")) for s in files])
    excl = excl[np.argsort(excl[:, 0], kind="stable")] if len(excl) else excl
    np.save(os.path.join(a.work, "pool", f"excluded_{block}.npy"), excl)
    np.save(os.path.join(a.work, "pool", f"excluded_u_{block}.npy"), np.ascontiguousarray(excl[:, 0]) if len(excl) else np.zeros(0, np.uint64))
    edges = shard_edges()
    man = {"version": "pool_v1", "block": block, "shards_range": [a_, b_],
           "source": "HuggingFaceFW/fineweb@9bb295ddab0e05d785b879661af7260fed5140fc data/CC-MAIN-2025-18 (300 files)",
           "tokenizer_sha256": T.sha256_of(os.path.join(a.work, "tokenizer")),
           "u_range": [edges[a_] / U64, edges[b_] / U64], "exclusions_from": a.exclusions,
           "shards": len(shards), "tokens": sum(r["tokens"] for r in shards), "docs": sum(r.get("docs", 0) for r in shards),
           "excluded_docs": int(len(excl)), "excluded_url": int((excl[:, 1] == 1).sum()) if len(excl) else 0,
           "excluded_ngram": int((excl[:, 1] == 2).sum()) if len(excl) else 0,
           "excluded_tokens": int(excl[:, 2].sum()) if len(excl) else 0,
           "excluded_list": f"excluded_{block}.npy (u, reason 1=url 2=50-gram, tokens); excluded_u_{block}.npy (sorted u only)",
           "shard_list": shards}
    json.dump(man, open(os.path.join(a.work, "pool", f"MANIFEST_{block}.json"), "w"), indent=1)
    with open(os.path.join(a.work, "pool", f"SHA256SUMS_{block}"), "w") as f:
        for r in shards:
            f.write(f"{r['sha256']}  {r['file']}\n")
    man_sha = sha256_file(os.path.join(a.work, "pool", f"SHA256SUMS_{block}"))
    print(json.dumps({k: v for k, v in man.items() if k != "shard_list"} | {"SHA256SUMS_sha256": man_sha}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["scan", "pool", "merge"])
    ap.add_argument("--parquet", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--procs", type=int, default=48)
    ap.add_argument("--shards", default="0:1024", help="pool/merge: shard block a:b (multiples of 32, or ending at 1750)")
    ap.add_argument("--exclusions", default="", help="pool: sorted uint64 array of excluded u (rebuild mode, no held-out sets needed)")
    ap.add_argument("--tree", default="", help="pool: parquet tree json (with --download)")
    ap.add_argument("--download", action="store_true", help="pool: download each missing parquet file, delete it after use")
    ap.add_argument("--cleanup", action="store_true", help="merge: delete a group's pieces once its shards are written")
    a = ap.parse_args()
    os.makedirs(a.work, exist_ok=True)
    {"scan": cmd_scan, "pool": cmd_pool, "merge": cmd_merge}[a.step](a)


if __name__ == "__main__":
    main()
