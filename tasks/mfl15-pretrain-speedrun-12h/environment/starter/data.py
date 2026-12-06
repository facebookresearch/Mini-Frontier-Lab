"""Contiguous-window loader over the GPT-2-token shards (llm.c format: 1024-byte header, then uint16 tokens).
Rank r reads shards r, r+W, ... of a seeded permutation; each batch row is the next (T+1)-token window."""
import glob, os
import numpy as np
import torch

HELDOUT = set(range(50, 999, 100))


def load_shard(path):
    header = np.fromfile(path, dtype=np.int32, count=256)
    assert header[0] == 20240520 and header[1] == 1, path
    return np.memmap(path, dtype=np.uint16, mode="r", offset=1024, shape=(int(header[2]),))


def rank_shards(data_dir, seed, rank, world):
    paths = sorted(glob.glob(os.path.join(data_dir, "edu_fineweb_train_*.bin")))
    assert paths and not any(int(p[-10:-4]) in HELDOUT for p in paths)
    order = np.random.default_rng(seed).permutation(len(paths))
    return [paths[i] for i in order[rank::world]]


def loader(data_dir, B, T, rank, world, seed, device):
    shards = rank_shards(data_dir, seed, rank, world)
    cpu = [torch.empty(2 * B * T, dtype=torch.long, pin_memory=True) for _ in range(2)]  # two host buffers
    done = [None, None]
    gpu = torch.empty(2 * B * T, dtype=torch.long, device=device)
    k = 0
    while True:
        for path in shards:
            tokens, pos = load_shard(path), 0
            while pos + B * T + 1 <= len(tokens):
                chunk = np.asarray(tokens[pos:pos + B * T + 1], dtype=np.int64)
                rows = np.lib.stride_tricks.as_strided(chunk, shape=(B, T + 1), strides=(T * 8, 8))
                k = 1 - k
                if done[k] is not None:
                    done[k].synchronize()      # never overwrite a host buffer whose copy is still queued
                cpu[k][:B * T].view(B, T).copy_(torch.from_numpy(rows[:, :-1].copy()))
                cpu[k][B * T:].view(B, T).copy_(torch.from_numpy(rows[:, 1:].copy()))
                gpu.copy_(cpu[k], non_blocking=True)
                done[k] = torch.cuda.Event(); done[k].record()
                pos += B * T
                yield gpu[:B * T].view(B, T), gpu[B * T:].view(B, T)
