"""Causal attention for inference, using kernels shipped with PyTorch 2.10."""
from types import SimpleNamespace

import torch
import torch.nn.functional as F


def fixed(q, k, v, causal=True, window_size=(-1, 0)):
    time = q.shape[1]
    left, right = window_size
    if q.is_cuda:
        return torch.ops.aten._flash_attention_forward(
            q, k, v, None, None, time, time, 0., causal, False,
            window_size_left=left, window_size_right=right)[0]
    q, k, v = (x.transpose(1, 2) for x in (q, k, v))
    grouped = q.shape[1] != k.shape[1]
    if left < 0 or left >= time:
        result = F.scaled_dot_product_attention(q, k, v, is_causal=causal, enable_gqa=grouped)
    else:
        pos = torch.arange(time, device=q.device)
        distance = pos[:, None] - pos[None, :]
        result = F.scaled_dot_product_attention(q, k, v, attn_mask=(distance >= 0) & (distance <= left),
                                                enable_gqa=grouped)
    return result.transpose(1, 2)


def variable(q, k, v, cu_q, cu_k, max_q, max_k, causal=True, window_size=(-1, 0)):
    left, right = window_size
    if q.is_cuda:
        return torch.ops.aten._flash_attention_forward(
            q, k, v, cu_q, cu_k, max_q, max_k, 0., causal, False,
            window_size_left=left, window_size_right=right)[0]
    bounds = cu_q.tolist()
    return torch.cat([fixed(q[a:b][None], k[a:b][None], v[a:b][None], causal, window_size)[0]
                      for a, b in zip(bounds, bounds[1:]) if a < b])


flash_attn = SimpleNamespace(flash_attn_func=fixed, flash_attn_varlen_func=variable)
