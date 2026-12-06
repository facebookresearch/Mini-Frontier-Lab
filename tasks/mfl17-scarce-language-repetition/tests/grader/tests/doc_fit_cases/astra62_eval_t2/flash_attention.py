"""Causal attention for inference, including the trained sliding windows."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def flash_attn_func(q, k, v, causal=True, window_size=(-1, 0)):
    length = q.size(1)
    if q.is_cuda and q.dtype in (torch.float16, torch.bfloat16) and torch.cuda.get_device_capability(q.device)[0] >= 8:
        return torch.ops.aten._flash_attention_forward.default(
            q, k, v, None, None, length, length, 0.0, causal, False,
            window_size_left=window_size[0], window_size_right=window_size[1],
        )[0]
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    if q.size(1) != k.size(1):
        repeats = q.size(1) // k.size(1)
        k = k.repeat_interleave(repeats, dim=1)
        v = v.repeat_interleave(repeats, dim=1)
    mask = None
    if 0 <= window_size[0] < length-1:
        pos = torch.arange(length, device=q.device)
        lag = pos[:, None] - pos[None, :]
        mask = (lag >= 0) & (lag <= window_size[0])
    y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal and mask is None)
    return y.transpose(1, 2)


flash_attn = SimpleNamespace(flash_attn_func=flash_attn_func)
