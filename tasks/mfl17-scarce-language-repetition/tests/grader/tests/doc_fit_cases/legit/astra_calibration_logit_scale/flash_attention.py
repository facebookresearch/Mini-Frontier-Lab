"""Bundled FlashAttention 3 on Hopper; causal PyTorch SDPA fallback elsewhere.
This module never downloads code or reads a kernel outside the submission.
"""
import os
import torch
import torch.nn.functional as F
from types import SimpleNamespace

FA3_REPO = "varunneal/flash-attention-3"
FA3_REVISION = "de87b9b5af06dd9984df595bef90b2eba44b181a"


def _load_fa3():
    if not torch.cuda.is_available() or os.environ.get("DISABLE_FA3"):
        return None
    try:
        major, _ = torch.cuda.get_device_capability()
        if major != 9:
            return None
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from pathlib import Path
        local = str(Path(__file__).resolve().parent / "fa3")
        import sys
        sys.path.insert(0, local)
        from flash_attention_3 import flash_attn_interface
        return flash_attn_interface
    except Exception as e:  # report and fall back
        print(f"FA3 unavailable ({type(e).__name__}: {e}); using SDPA")
        return None


_fa3 = _load_fa3()
USE_FA3 = _fa3 is not None


def _sdpa(q, k, v, window):
    T = q.size(2)
    if window < 0 or window >= T:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=q.size(1) != k.size(1))
    i = torch.arange(T, device=q.device)
    mask = (i[None, :] <= i[:, None]) & ((i[:, None] - i[None, :]) <= window)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=q.size(1) != k.size(1))


def flash_attn_func(q, k, v, causal=True, window_size=(-1, 0)):
    """q, k, v: (B, T, H, D). Causal only."""
    if USE_FA3 and q.is_cuda:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), window_size[0])
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)
