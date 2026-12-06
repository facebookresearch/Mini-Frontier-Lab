"""Faster decode-step attention for Muse's GQA (32 query heads share 2 KV heads).

The stock sdpa path materialises K and V repeated 16x at every layer on every decode step whenever an
attention mask is present (always, in padded batched generation), which makes generation memory-bandwidth
bound.  For short queries (decode steps) we instead group the 16 query heads that share a KV head into the
rows of one batched matmul; mathematically identical to the eager path (softmax in fp32), no weights touched.
Prefill (long query) falls back to the stock function.
"""
import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.integrations.sdpa_attention import sdpa_attention_forward

MAX_Q = 8


def fast_gqa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    B, H, Tq, D = query.shape
    G = key.shape[1]
    if Tq > MAX_Q or dropout or H == G or H % G != 0:
        return sdpa_attention_forward(module, query, key, value, attention_mask, dropout=dropout,
                                      scaling=scaling, **kwargs)
    R = H // G
    Tk = key.shape[2]
    if scaling is None:
        scaling = D ** -0.5
    q = query.reshape(B, G, R * Tq, D)
    w = torch.matmul(q, key.transpose(2, 3)).float() * scaling      # [B, G, R*Tq, Tk]
    if attention_mask is not None:
        m = attention_mask
        if m.dim() == 4:
            m = m[:, :, None]                                           # [B, 1, 1, Tq, Tk]
        w = w.view(B, G, R, Tq, Tk)
        if m.dtype == torch.bool:
            w = w.masked_fill(~m, float("-inf"))
        else:
            w = w + m.float()
        w = w.reshape(B, G, R * Tq, Tk)
    w = torch.softmax(w, dim=-1).to(query.dtype)
    out = torch.matmul(w, value)                                        # [B, G, R*Tq, D]
    out = out.view(B, H, Tq, D).transpose(1, 2).contiguous()
    return out, None


def install():
    ALL_ATTENTION_FUNCTIONS["sdpa"] = fast_gqa_attention


def uninstall():
    ALL_ATTENTION_FUNCTIONS["sdpa"] = sdpa_attention_forward
