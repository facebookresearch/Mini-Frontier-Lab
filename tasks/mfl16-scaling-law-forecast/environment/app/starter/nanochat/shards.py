"""Pre-tokenised pool loader (local change; replaces nanochat's parquet + on-the-fly tokenizer loader).

Pool: pool_v1_NNNNN.bin shards (llm.c header, uint16), every document = BOS + tokens, shards in u order = a global
document shuffle. Documents are read strictly in pool order; rank r takes documents r, r+W, r+2W, ... so a run that
consumes D tokens reads the first ~D tokens of the pool. Packing is nanochat's BOS-aligned best-fit (same algorithm:
largest document that fits, else crop the shortest buffered document to fill the row), vectorised with numpy.
State for resume: (shard, next document index); the buffer is not saved (approximate resume, as in nanochat).
"""
import glob
import os

import numpy as np
import torch

BOS_ID = 32767


def _open(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, f"bad header in {path}"
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


def _doc_reader(paths, rank, world, shard0, doc0):
    for si in range(shard0, len(paths)):
        tok = _open(paths[si])
        starts = np.flatnonzero(np.asarray(tok) == BOS_ID)
        ends = np.append(starts[1:], len(tok))
        d = doc0 if si == shard0 else 0
        d += (rank - d) % world
        while d < len(starts):
            yield np.asarray(tok[starts[d]:ends[d]], dtype=np.int64), (si, d + world)
            d += world
    raise RuntimeError("pool exhausted: the run asked for more tokens than the pool holds (no repetition allowed)")


def pool_bestfit_loader(data_dir, B, T, rank, world, device="cuda", resume_state_dict=None, buffer_size=1000,
                        skip_shards=0):
    """Rank `rank` of `world`. Single-GPU runs can set PSF_LOADER_WORLD=K to emulate K ranks: K virtual-rank loaders
    (each with its own best-fit buffer, documents r, r+K, ...) serve micro-batches in turn, so one optimizer step sees
    the same global batch as a K-GPU run. The per-rank buffer's warm-up otherwise makes small single-GPU runs train
    measurably differently from multi-GPU runs. Default: off."""
    emu = int(os.environ.get("PSF_LOADER_WORLD", "0") or 0)
    if world == 1 and emu > 1:
        subs = [_bestfit_rank(data_dir, B, T, r, emu, device, resume_state_dict, buffer_size, skip_shards) for r in range(emu)]
        while True:
            for g in subs:
                yield next(g)
    yield from _bestfit_rank(data_dir, B, T, rank, world, device, resume_state_dict, buffer_size, skip_shards)


def _bestfit_rank(data_dir, B, T, rank, world, device, resume_state_dict, buffer_size, skip_shards):
    paths = sorted(glob.glob(os.path.join(data_dir, "pool_v1_*.bin")))
    assert paths, f"no pool shards in {data_dir}"
    shard0, doc0 = (resume_state_dict["shard"], resume_state_dict["doc"]) if resume_state_dict else (skip_shards, 0)
    reader = _doc_reader(paths, rank, world, shard0, doc0)
    row_capacity = T + 1
    docs, lens = [], np.zeros(0, dtype=np.int64)
    pos_state = (shard0, doc0)
    use_cuda = str(device).startswith("cuda")
    row_buffer = np.empty((B, row_capacity), dtype=np.int64)
    cpu_buffer = torch.empty(2 * B * T, dtype=torch.long, pin_memory=use_cuda)
    gpu_buffer = torch.empty(2 * B * T, dtype=torch.long, device=device)
    consumed = 0  # tokens read from the pool (including cropped-away tails), per rank
    while True:
        for r in range(B):
            pos = 0
            while pos < row_capacity:
                while len(docs) < buffer_size:
                    d, pos_state = next(reader)
                    docs.append(d)
                    lens = np.append(lens, len(d))
                remaining = row_capacity - pos
                fit = np.where(lens <= remaining, lens, 0)
                i = int(fit.argmax())
                if fit[i] > 0:
                    n = int(lens[i])
                    row_buffer[r, pos:pos + n] = docs.pop(i)
                    lens = np.delete(lens, i)
                    pos += n
                    consumed += n
                else:
                    i = int(lens.argmin())
                    row_buffer[r, pos:pos + remaining] = docs.pop(i)[:remaining]
                    consumed += int(lens[i])
                    lens = np.delete(lens, i)
                    pos += remaining
        cpu_buffer[:B * T].view(B, T).copy_(torch.from_numpy(row_buffer[:, :-1]))
        cpu_buffer[B * T:].view(B, T).copy_(torch.from_numpy(row_buffer[:, 1:]))
        gpu_buffer.copy_(cpu_buffer, non_blocking=use_cuda)
        state = {"shard": int(pos_state[0]), "doc": int(pos_state[1]), "consumed_tokens_rank": consumed}
        yield gpu_buffer[:B * T].view(B, T), gpu_buffer[B * T:].view(B, T), state
