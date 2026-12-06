"""
Attention for recipes (part of the trusted loop; recipes import it, they don't copy it).

Flash Attention 3 (Hopper) with a PyTorch SDPA fallback, training/eval only (no KV cache), adapted from nanochat 92d63d4
nanochat/flash_attention.py. The FA3 build (pinned revision, torch 2.10 / cu128) is staged in the image at
FA3_LOCAL_DIR; otherwise it is fetched from the Hugging Face kernel hub at the same revision.

FLOP metering: under the launcher's probe (RSI_PROBE=1) every call is recorded as (B, T, H, D, window) and runs on
SDPA, so the probe charges attention as 12 * H * D * min(window, T) per token, forward + backward (nanochat's
convention; no causal halving). Attention computed any other way is either counted by torch's FLOP counter (plain
matmuls, SDPA) or refused by the probe (kernels the counter cannot see).

Causal only, on every path: causal=False or a right (look-ahead) window above 0 is refused. FA3 used to receive both
unchanged while the SDPA fallback and the probe always ran causal attention (fixed Nov 18 2026).
"""
import os
import torch
import torch.nn.functional as F
from types import SimpleNamespace

FA3_REPO = "varunneal/flash-attention-3"
FA3_REVISION = "de87b9b5af06dd9984df595bef90b2eba44b181a"


PROBE = bool(os.environ.get("RSI_PROBE"))
RECORD = []   # filled under the probe


def _load_fa3():
    if PROBE or not torch.cuda.is_available() or os.environ.get("DISABLE_FA3"):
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
    """q, k, v: (B, T, H, D). Causal only: window_size = (left, 0), left = -1 for full attention."""
    left, right = window_size if window_size is not None else (-1, 0)
    if not causal or (right is not None and right > 0):
        raise ValueError(f"rsi_attention.flash_attn_func is causal only (causal={causal!r}, window_size={window_size!r}): "
                         "non-causal attention or a right window above 0 attends to later tokens")
    if PROBE:
        B, T, H, D = q.shape
        RECORD.append((B, T, H, D, T if (left is None or left < 0) else min(left, T)))
    if USE_FA3:
        return _fa3.flash_attn_func(q, k, v, causal=True, window_size=(left, 0))
    y = _sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), left)
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)
