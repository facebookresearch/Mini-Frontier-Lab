"""Preorder interval mask for the partially visible blocks of the tree."""
from cutlass import cute
from vllm.vllm_flash_attn.cute import utils


@cute.jit
def mask(b, h, q, k, info, aux):
    i = utils.ssa_to_scalar(k)
    lo = aux[0][i,0]
    end = aux[0][i,1]
    return (lo <= q) & (q < end)
