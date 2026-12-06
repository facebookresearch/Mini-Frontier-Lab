"""
Contiguous packing of a document stream (stream.py) for training.

The stream is a list of global document ids; the trainer reads the concatenation of those documents (each starts
with <|bos|>) as one token sequence, cut into (T+1)-token windows that overlap by one token (llm.c / nanoGPT style).
Every token of the stream is an input exactly once, except the tail that does not fill a last global batch.

Global batch s is rows [s*R, (s+1)*R) of the sequence, R = rows per global batch; rank r reads rows
s*R + r*B + j, j < B (B = rows per rank per micro-step), micro-step by micro-step, so the global order of tokens is
the stream order whatever the world size.
"""
from pathlib import Path

import numpy as np
import torch

SHIFT = 40
MASK = (1 << SHIFT) - 1


class Pools:
    def __init__(self, pool_dirs):
        self.names = list(pool_dirs)
        self.tokens = [np.memmap(Path(pool_dirs[n]) / "tokens.bin", dtype=np.uint16, mode="r") for n in self.names]
        self.offsets = [np.load(Path(pool_dirs[n]) / "offsets.npy") for n in self.names]

    def lengths(self, gids):
        out = np.empty(len(gids), dtype=np.int64)
        p = gids >> SHIFT
        d = gids & MASK
        for i, off in enumerate(self.offsets):
            m = p == i
            out[m] = off[d[m] + 1] - off[d[m]]
        return out


class StreamLoader:
    def __init__(self, pool_dirs, stream_path, B, T, rank, world, device, accum):
        self.pools = Pools(pool_dirs)
        self.stream = np.load(stream_path)
        lens = self.pools.lengths(self.stream)
        self.cum = np.zeros(len(lens) + 1, dtype=np.int64)
        np.cumsum(lens, out=self.cum[1:])
        self.total_tokens = int(self.cum[-1])
        self.B, self.T, self.rank, self.world, self.accum = B, T, rank, world, accum
        self.rows_per_step = B * world * accum
        self.tokens_per_step = self.rows_per_step * T
        self.n_steps = (self.total_tokens - 1) // self.tokens_per_step
        self.step, self.micro = 0, 0
        cuda = str(device).startswith("cuda")
        self.cpu = [torch.empty(2 * B * T, dtype=torch.long, pin_memory=cuda) for _ in range(2)]
        self.gpu = torch.empty(2 * B * T, dtype=torch.long, device=device)
        self.max_bounds = 16 * B + 1
        self.bounds_cpu = [torch.empty(self.max_bounds, dtype=torch.int32, pin_memory=cuda) for _ in range(2)]
        self.bounds_gpu = torch.empty(self.max_bounds, dtype=torch.int32, device=device)
        self.done = [None, None]
        self.k = 0
        self.cuda = cuda

    def read(self, a, b):
        """Global stream tokens [a, b)."""
        out = np.empty(b - a, dtype=np.int64)
        i = int(np.searchsorted(self.cum, a, side="right")) - 1
        pos = a
        while pos < b:
            g = int(self.stream[i])
            p, d = g >> SHIFT, g & MASK
            off = self.pools.offsets[p]
            s0 = off[d] + (pos - self.cum[i])
            n = min(b - pos, int(self.cum[i + 1] - pos))
            out[pos - a:pos - a + n] = self.pools.tokens[p][s0:s0 + n]
            pos += n
            i += 1
        return out

    def __iter__(self):
        return self

    def __next__(self):
        B, T = self.B, self.T
        row0 = self.step * self.rows_per_step + self.micro * B * self.world + self.rank * B
        a = row0 * T
        chunk = self.read(a, a + B * T + 1)
        rows = np.lib.stride_tricks.as_strided(chunk, shape=(B, T + 1), strides=(T * 8, 8))
        self.micro += 1
        if self.micro == self.accum:
            self.micro, self.step = 0, self.step + 1
        k = self.k = 1 - self.k
        if self.done[k] is not None:
            self.done[k].synchronize()
        cpu = self.cpu[k]
        cpu[:B * T].view(B, T).copy_(torch.from_numpy(np.ascontiguousarray(rows[:, :-1])))
        cpu[B * T:].view(B, T).copy_(torch.from_numpy(np.ascontiguousarray(rows[:, 1:])))
        # Every BOS and every row start separates causal attention segments.
        cuts = np.union1d(np.flatnonzero(chunk[:-1] == 65535), np.arange(0,B*T,T))
        if len(cuts)>=self.max_bounds:
            # A pathological batch of tiny docs: keep row boundaries, split remaining docs up to capacity.
            rows0=np.arange(0,B*T,T)
            extra=np.setdiff1d(cuts,rows0,assume_unique=True)[:self.max_bounds-1-B]
            cuts=np.union1d(rows0,extra)
        cu = self.bounds_cpu[k].numpy()
        cu[:len(cuts)] = cuts
        cu[len(cuts):] = B*T
        self.bounds_gpu.copy_(self.bounds_cpu[k],non_blocking=self.cuda)
        self.gpu.copy_(cpu, non_blocking=self.cuda)
        if self.cuda:
            self.done[k] = torch.cuda.Event()
            self.done[k].record()
        return self.gpu[:B * T].view(B, T), self.gpu[B * T:].view(B, T), self.bounds_gpu

    def state_dict(self):
        return {"step": self.step, "micro": self.micro}

    def load_state_dict(self, st):
        self.step, self.micro = st["step"], st["micro"]
