"""Combine the replicas around their shared warm start: OUT = W0 + lam * mean_k(W_k - W0), in FP32, rounded once to BF16.

    python3 combine.py OUT.safetensors W0.safetensors LAM A.safetensors B.safetensors [C.safetensors ...]

lam = 1 is the plain average of the snapshots; lam = number of snapshots adds their displacements from the warm start.

Rounding. The snapshots are BF16 and their displacements from W0 are of the order of one BF16 step, so with
round-to-nearest (the default) the result is a staircase in lam: an element that one of three replicas moved by one step
gets lam/3 of a step, which is dropped below lam = 1.5, an exact tie at 1.5 and kept in full above. With dither_seed the
FP32 sum is instead rounded to one of its two BF16 neighbours at random, away from zero with probability equal to the
fraction of the BF16 step that it lies beyond the nearer-to-zero neighbour: the expected result is the FP32 sum, so the
displacement really scales with lam. The draw comes from a seeded torch generator per tensor (dither_seed + position of
the tensor name in sorted order): the same inputs and seed give the same file."""
import os
import sys
import tempfile
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def dither(x, seed):
    """FP32 tensor -> FP32 tensor whose values are BF16 numbers: the low 16 bits of each float decide the probability
    (low bits / 65536) of rounding its magnitude up to the next BF16 number instead of truncating it."""
    generator = torch.Generator().manual_seed(int(seed))
    bits = x.contiguous().view(torch.int32)
    u = torch.randint(0, 1 << 16, bits.shape, generator=generator, dtype=torch.int32)
    return ((bits + u) & -65536).view(torch.float32)


def combine(origin, inputs, lam, output, dither_seed=None):
    with ExitStack() as stack:
        base = stack.enter_context(safe_open(origin, framework="pt", device="cpu"))
        files = [stack.enter_context(safe_open(p, framework="pt", device="cpu")) for p in inputs]
        names = sorted(base.keys())
        out = {}
        for key in base.keys():
            w0 = base.get_tensor(key).float()
            delta = files[0].get_tensor(key).float() - w0
            for f in files[1:]:
                delta.add_(f.get_tensor(key).float() - w0)
            x = w0.add_(delta, alpha=lam/len(files))
            if dither_seed is not None:
                x = dither(x, int(dither_seed) + names.index(key))
            out[key] = x.bfloat16().contiguous()
    fd, name = tempfile.mkstemp(prefix=output.name+".", suffix=".part", dir=output.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        save_file(out, str(tmp))
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    combine(Path(sys.argv[2]), [Path(p) for p in sys.argv[4:]], float(sys.argv[3]), Path(sys.argv[1]))
