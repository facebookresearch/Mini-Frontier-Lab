"""Causal attention using the bundled FA3 kernel, with a PyTorch fallback."""
from types import SimpleNamespace
import os

import torch
import torch.nn.functional as F


def _load_fa3():
    if not torch.cuda.is_available() or os.environ.get('DISABLE_FA3'):
        return None
    if torch.cuda.get_device_capability()[0] != 9:
        return None
    try:
        from flash_attention_3 import flash_attn_interface
        return flash_attn_interface
    except (ImportError, OSError):
        return None


_fa3 = _load_fa3()
USE_FA3 = _fa3 is not None


def flash_attn_func(q, k, v, causal=True, window_size=(-1, 0)):
    if USE_FA3 and q.is_cuda:
        return _fa3.flash_attn_func(q, k, v, causal=True, window_size=window_size)
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    length, window = q.size(2), window_size[0]
    if window < 0 or window >= length:
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.size(1) != k.size(1))
    else:
        i = torch.arange(length, device=q.device)
        mask = (i[None, :] <= i[:, None]) & ((i[:, None] - i[None, :]) <= window)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)
