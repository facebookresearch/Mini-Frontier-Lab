"""Causal attention using the bundled Hopper kernel, with PyTorch SDPA fallback."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F

_fa3 = None
if torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9:
    try:
        from flash_attention_3 import flash_attn_interface as _fa3
    except (ImportError, OSError, RuntimeError):
        _fa3 = None

USE_FA3 = _fa3 is not None


def flash_attn_func(q, k, v, causal=True, window_size=(-1, 0)):
    if USE_FA3 and q.is_cuda:
        return _fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)
    q, k, v = (t.transpose(1, 2) for t in (q, k, v))
    length = q.size(2)
    window = window_size[0]
    if window < 0 or window >= length:
        result = F.scaled_dot_product_attention(q, k, v, is_causal=True,
                                                enable_gqa=q.size(1) != k.size(1))
    else:
        positions = torch.arange(length, device=q.device)
        distance = positions[:, None] - positions[None, :]
        mask = (distance >= 0) & (distance <= window)
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                                enable_gqa=q.size(1) != k.size(1))
    return result.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)
