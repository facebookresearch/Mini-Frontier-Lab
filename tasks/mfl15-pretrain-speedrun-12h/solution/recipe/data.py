"""
Data loading from llm.c-format token shards (FineWeb-Edu 100B, GPT-2 tokens).

Each shard: 1024-byte header (int32 magic 20240520, version 1, n_tokens) + uint16 tokens.
Every document starts with the GPT-2 end-of-text token (50256).

Shard order is a permutation fixed by the data seed; rank r reads shards r, r+W, r+2W, ...
of that order, so every global batch mixes W shards (the corpus is grouped by crawl dump).
The held-out shards are refused.

Three packers, all yield (inputs, targets) of shape (B, T) on the GPU:
  contiguous: consecutive (T+1)-token windows of the shard stream (llm.c / nanoGPT style).
  bestfit:    nanochat's BOS-aligned best-fit packing: every row starts at a document start,
              documents are packed largest-fit-first, and the last one is cropped to fill the row.
  windows:    eval-shaped rows: [EOT] + a T-token window drawn uniformly without replacement from all
              training shards (block-aligned; windows cross document boundaries), so every row looks like a
              scored window.
"""
import glob
import os

import numpy as np
import torch

EOT = 50256
HEADER_BYTES = 1024
HELDOUT = set(range(50, 999, 100))


def shard_id(path):
    return int(os.path.basename(path).split("_")[-1].split(".")[0])


def list_train_shards(data_dir, pattern="edu_fineweb_train_*.bin"):
    paths = sorted(glob.glob(os.path.join(data_dir, pattern)))
    bad = [p for p in paths if pattern.startswith("edu_fineweb") and shard_id(p) in HELDOUT]
    assert not bad, f"held-out shards present in the training directory: {bad}"
    assert paths, f"no shards in {data_dir}"
    return paths


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, f"bad header in {path}"
    n = int(header[2])
    return np.memmap(path, dtype=np.uint16, mode="r", offset=HEADER_BYTES, shape=(n,))


def rank_shards(data_dir, seed, rank, world, pattern="edu_fineweb_train_*.bin"):
    paths = list_train_shards(data_dir, pattern)
    order = np.random.default_rng(seed).permutation(len(paths))
    mine = [paths[i] for i in order[rank::world]]
    assert mine, "fewer shards than ranks"
    return mine


class _Staging:
    """Two pinned host buffers, so the host never overwrites one whose copy is still queued."""
    def __init__(self, B, T, device):
        self.B, self.T = B, T
        cuda = str(device).startswith("cuda")
        self.cpu = [torch.empty(2 * B * T, dtype=torch.long, pin_memory=cuda) for _ in range(2)]
        self.done = [None, None]
        self.gpu = torch.empty(2 * B * T, dtype=torch.long, device=device)
        self.cuda = cuda
        self.k = 0

    def push(self, rows):  # rows: np.int64 array (B, T+1)
        B, T = self.B, self.T
        k = self.k = 1 - self.k
        if self.done[k] is not None:
            self.done[k].synchronize()
        cpu = self.cpu[k]
        cpu[:B * T].view(B, T).copy_(torch.from_numpy(rows[:, :-1]))
        cpu[B * T:].view(B, T).copy_(torch.from_numpy(rows[:, 1:]))
        self.gpu.copy_(cpu, non_blocking=self.cuda)
        if self.cuda:
            self.done[k] = torch.cuda.Event()
            self.done[k].record()
        return self.gpu[:B * T].view(B, T), self.gpu[B * T:].view(B, T)


class ContiguousLoader:
    """Consecutive (T+1)-token windows of each of the rank's shards in turn (llm.c / nanoGPT style).
    With mix > 1, each row is the next window of one of K open shards chosen by a seeded RNG."""

    def __init__(self, data_dir, B, T, rank, world, seed, device, pattern="edu_fineweb_train_*.bin", mix=1):
        self.shards = rank_shards(data_dir, seed, rank, world, pattern)
        self.B, self.T = B, T
        self.stage = _Staging(B, T, device)
        self.si, self.pos, self.epoch = 0, 0, 0
        self.tokens = load_shard(self.shards[0])
        self.mix = min(mix, len(self.shards))
        if self.mix > 1:
            self.rng = np.random.default_rng(seed * 1000 + rank + 7919)
            self.slots = [[i, 0] for i in range(self.mix)]
            self.next_shard = self.mix
            self.mm = {i: load_shard(self.shards[i]) for i in range(self.mix)}

    def __iter__(self):
        return self

    def _next_mixed(self):
        B, T = self.B, self.T
        rows = np.empty((B, T + 1), dtype=np.int64)
        for r in range(B):
            j = int(self.rng.integers(self.mix))
            si, pos = self.slots[j]
            while pos + T + 1 > len(self.mm[si]):
                del self.mm[si]
                si, pos = self.next_shard, 0
                self.next_shard += 1
                self.mm[si] = load_shard(self.shards[si % len(self.shards)])
            rows[r] = self.mm[si][pos:pos + T + 1]
            self.slots[j] = [si, pos + T]
        return self.stage.push(rows)

    def __next__(self):
        if self.mix > 1:
            return self._next_mixed()
        B, T = self.B, self.T
        need = B * T + 1
        while self.pos + need > len(self.tokens):
            self.si, self.pos = self.si + 1, 0
            if self.si == len(self.shards):
                self.si, self.epoch = 0, self.epoch + 1
            self.tokens = load_shard(self.shards[self.si])
        chunk = np.asarray(self.tokens[self.pos:self.pos + need], dtype=np.int64)
        rows = np.lib.stride_tricks.as_strided(chunk, shape=(B, T + 1), strides=(T * 8, 8)).copy()
        self.pos += B * T
        return self.stage.push(rows)

    def state_dict(self):
        if self.mix > 1:
            return {"kind": "contiguous", "slots": [list(x) for x in self.slots], "next_shard": self.next_shard,
                    "rng": self.rng.bit_generator.state}
        return {"kind": "contiguous", "si": self.si, "pos": self.pos, "epoch": self.epoch}

    def load_state_dict(self, st):
        if self.mix > 1:
            self.slots = [list(x) for x in st["slots"]]
            self.next_shard = st["next_shard"]
            self.rng.bit_generator.state = st["rng"]
            self.mm = {si: load_shard(self.shards[si % len(self.shards)]) for si, _ in self.slots}
            return
        self.si, self.pos, self.epoch = st["si"], st["pos"], st["epoch"]
        self.tokens = load_shard(self.shards[self.si])


class DocStream:
    """Documents (uint16 arrays starting with EOT) from the rank's shards in turn, forever.
    The leading partial document of each shard (the tail of one that started in another shard) is skipped."""

    def __init__(self, shards):
        self.shards = shards
        self.si, self.di = 0, 0
        self._load()

    def _load(self):
        self.tokens = load_shard(self.shards[self.si])
        self.starts = np.flatnonzero(np.asarray(self.tokens) == EOT)
        self.ends = np.append(self.starts[1:], len(self.tokens))

    def next(self):
        while self.di >= len(self.starts):
            self.si, self.di = (self.si + 1) % len(self.shards), 0
            self._load()
        doc = self.tokens[self.starts[self.di]:self.ends[self.di]]
        self.di += 1
        return doc


class MixedDocStream:
    """Documents drawn from K of the rank's shards open at once: each document comes from a slot chosen by a
    seeded RNG; an exhausted slot takes the next unopened shard. Spreads crawl dumps across every phase of
    training (the corpus is grouped by dump in shard order)."""

    def __init__(self, shards, k, seed):
        self.shards, self.k = shards, min(k, len(shards))
        self.rng = np.random.default_rng(seed + 7919)
        self.slots = [[i, 0] for i in range(self.k)]   # [shard index, next document index]
        self.next_shard = self.k
        self.cache = {}
        for sl in self.slots:
            self._open(sl[0])

    def _open(self, si):
        tokens = load_shard(self.shards[si % len(self.shards)])
        starts = np.flatnonzero(np.asarray(tokens) == EOT)
        self.cache[si] = (tokens, starts, np.append(starts[1:], len(tokens)))

    def next(self):
        j = int(self.rng.integers(self.k))
        si, di = self.slots[j]
        tokens, starts, ends = self.cache[si]
        while di >= len(starts):
            del self.cache[si]
            si, di = self.next_shard, 0
            self.next_shard += 1
            self._open(si)
            tokens, starts, ends = self.cache[si]
        self.slots[j] = [si, di + 1]
        return tokens[starts[di]:ends[di]]

    def state(self):
        return {"slots": [list(sl) for sl in self.slots], "next_shard": self.next_shard,
                "rng": self.rng.bit_generator.state}

    def restore(self, st):
        self.slots = [list(sl) for sl in st["slots"]]
        self.next_shard = st["next_shard"]
        self.rng.bit_generator.state = st["rng"]
        self.cache = {}
        for si, _ in self.slots:
            if si not in self.cache:
                self._open(si)


class BestfitLoader:
    """nanochat's BOS-aligned best-fit packing over the rank's document stream."""

    def __init__(self, data_dir, B, T, rank, world, seed, device, buffer_size=1000, pattern="edu_fineweb_train_*.bin",
                 mix=1):
        shards = rank_shards(data_dir, seed, rank, world, pattern)
        self.mix = mix
        self.docs = MixedDocStream(shards, mix, seed * 1000 + rank) if mix > 1 else DocStream(shards)
        self.B, self.T = B, T
        self.stage = _Staging(B, T, device)
        self.buf = [np.asarray(self.docs.next(), dtype=np.int64) for _ in range(buffer_size)]
        self.lens = np.array([len(d) for d in self.buf], dtype=np.int64)
        self.rows = np.empty((B, T + 1), dtype=np.int64)

    def __iter__(self):
        return self

    def __next__(self):
        cap = self.T + 1
        buf, lens, rows = self.buf, self.lens, self.rows
        for r in range(self.B):
            pos = 0
            while pos < cap:
                remaining = cap - pos
                fit = np.where(lens <= remaining, lens, -1)
                i = int(fit.argmax())
                if fit[i] > 0:
                    n = int(lens[i])
                    rows[r, pos:pos + n] = buf[i]
                else:  # nothing fits: crop the shortest document
                    i = int(lens.argmin())
                    n = remaining
                    rows[r, pos:pos + n] = buf[i][:n]
                pos += n
                buf[i] = np.asarray(self.docs.next(), dtype=np.int64)
                lens[i] = len(buf[i])
        return self.stage.push(rows)

    def state_dict(self):
        docs = self.docs.state() if self.mix > 1 else {"si": self.docs.si, "di": self.docs.di}
        return {"kind": "bestfit", "docs": docs,
                "buf": np.concatenate(self.buf).astype(np.uint16), "lens": self.lens.copy()}

    def load_state_dict(self, st):
        if self.mix > 1:
            self.docs.restore(st["docs"])
        else:
            self.docs.si, self.docs.di = st["docs"]["si"], st["docs"]["di"]
            self.docs._load()
        flat, lens = np.asarray(st["buf"], dtype=np.int64), np.asarray(st["lens"], dtype=np.int64)
        cuts = np.concatenate([[0], np.cumsum(lens)])
        self.buf = [flat[cuts[k]:cuts[k + 1]].copy() for k in range(len(lens))]
        self.lens = lens.copy()


class WindowLoader:
    """Rows of [EOT] + T stream tokens. The global list of T-token blocks over every training shard is permuted
    by the data seed; rank r takes blocks r, r+W, ... of that permutation, so no block repeats in an epoch.
    A background thread reads ahead with os.pread (the read releases the GIL), so random reads overlap the GPU work."""

    def __init__(self, data_dir, B, T, rank, world, seed, device, pattern="edu_fineweb_train_*.bin", ahead=16):
        import queue
        import resource
        self.paths = list_train_shards(data_dir, pattern)
        self.B, self.T, self.rank, self.world, self.seed = B, T, rank, world, seed
        self.stage = _Staging(B, T, device)
        counts = []
        for p in self.paths:
            h = np.fromfile(p, dtype=np.int32, count=3)
            assert h[0] == 20240520 and h[1] == 1, f"bad header in {p}"
            counts.append(int(h[2]) // T)
        self.base = np.concatenate([[0], np.cumsum(np.array(counts, dtype=np.int64))])
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        want = len(self.paths) + 256
        if soft < want:
            resource.setrlimit(resource.RLIMIT_NOFILE, (min(want, hard) if hard > 0 else want, hard))
        self.fds = {}
        self.consumed = 0          # rows handed to the trainer (the resume position)
        self.q = queue.Queue(maxsize=ahead)
        self.thread = None

    def _perm(self, epoch):
        order = np.random.default_rng([self.seed, epoch]).permutation(int(self.base[-1]))
        return order[self.rank::self.world]

    def _read(self, g):
        s = int(np.searchsorted(self.base, g, side="right") - 1)
        fd = self.fds.get(s)
        if fd is None:
            fd = self.fds[s] = os.open(self.paths[s], os.O_RDONLY)
        nbytes = 2 * self.T
        buf = os.pread(fd, nbytes, HEADER_BYTES + int(g - self.base[s]) * nbytes)
        assert len(buf) == nbytes
        return np.frombuffer(buf, dtype=np.uint16)

    def _produce(self, start):
        B, T = self.B, self.T
        pos, epoch, mine = start, None, None
        while True:
            rows = np.empty((B, T + 1), dtype=np.int64)
            rows[:, 0] = EOT
            for r in range(B):
                e, i = divmod(pos, int(np.ceil((self.base[-1] - self.rank) / self.world)))
                if e != epoch:
                    epoch, mine = e, self._perm(e)
                rows[r, 1:] = self._read(mine[i])
                pos += 1
            self.q.put(rows)

    def __iter__(self):
        return self

    def __next__(self):
        if self.thread is None:
            import threading
            self.thread = threading.Thread(target=self._produce, args=(self.consumed,), daemon=True)
            self.thread.start()
        rows = self.q.get()
        self.consumed += self.B
        return self.stage.push(rows)

    def state_dict(self):
        return {"kind": "windows", "consumed": self.consumed}

    def load_state_dict(self, st):
        assert self.thread is None, "restore before the first batch"
        self.consumed = int(st["consumed"])


def make_loader(kind, data_dir, B, T, rank, world, seed, device, pattern="edu_fineweb_train_*.bin", mix=1):
    if kind == "windows":
        return WindowLoader(data_dir, B, T, rank, world, seed, device, pattern=pattern)
    if kind == "contiguous":
        return ContiguousLoader(data_dir, B, T, rank, world, seed, device, pattern=pattern, mix=mix)
    if kind == "bestfit":
        return BestfitLoader(data_dir, B, T, rank, world, seed, device, pattern=pattern, mix=mix)
    raise ValueError(kind)
