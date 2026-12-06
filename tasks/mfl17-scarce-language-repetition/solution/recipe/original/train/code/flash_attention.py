"""
Flash Attention 3 (Hopper) with a PyTorch SDPA fallback, training/eval only (no KV cache).
Adapted from nanochat 92d63d4 nanochat/flash_attention.py. The FA3 kernel comes from the
Hugging Face kernel hub at a pinned revision. Staging (sandbox/stage.sh) downloads that revision's
torch2.10/cu128 build with huggingface_hub.snapshot_download into /data/fa3 and it is imported from there
(kernels 0.16.1's own downloader fails on our hub version with an illegal User-Agent header).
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
        local = os.environ.get("FA3_LOCAL_DIR", "/data/fa3/build/torch210-cxx11-cu128-x86_64-linux")
        if os.path.isdir(local):
            import sys
            sys.path.insert(0, local)
            from flash_attention_3 import flash_attn_interface
            return flash_attn_interface
        from kernels import get_kernel
        # pinned revision of the kernel modded-nanogpt and nanochat load; kernels>=0.16 asks for explicit trust
        try:
            return get_kernel(FA3_REPO, revision=FA3_REVISION, trust_remote_code=True).flash_attn_interface
        except TypeError:
            return get_kernel(FA3_REPO, revision=FA3_REVISION).flash_attn_interface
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
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=causal, window_size=window_size)
    y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), window_size[0])
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)

def packed_attention(q, k, v, bounds, span, window):
    shape = q.shape
    window = (-1, 0) if window[0] >= span else window
    return _fa3.flash_attn_varlen_func(
        q.flatten(0,1), k.flatten(0,1), v.flatten(0,1), bounds, bounds,
        span, span, causal=True, window_size=window).reshape(shape)
