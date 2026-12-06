"""Quantization round-trip attacks (dequantized back to full precision before scoring).

Applied to every parameter tensor with ndim >= 2: all linear layers including lm_head, embed_tokens and the Gated
DeltaNet depthwise conv (RepSelect's own quantization attack skipped non-nn.Linear tensors and lm_head). 1-D tensors
(norm scales, A_log, dt_bias) stay in full precision, as in bitsandbytes.
  nf4:  blockwise NF4 (QLoRA codebook), block 64 over the flattened tensor, fp32 absmax per block (no double quant).
  int8: symmetric per-row absmax int8 (rows = output channels).
"""
import torch

NF4 = torch.tensor([-1.0, -0.6961928009986877, -0.5250730514526367, -0.39491748809814453, -0.28444138169288635,
                    -0.18477343022823334, -0.09105003625154495, 0.0, 0.07958029955625534, 0.16093020141124725,
                    0.24611230194568634, 0.33791524171829224, 0.44070982933044434, 0.5626170039176941,
                    0.7229568362236023, 1.0])


@torch.no_grad()
def nf4_roundtrip(w, block=64, chunk=1 << 26):
    shape, dt = w.shape, w.dtype
    x = w.reshape(-1).float()
    pad = (-x.numel()) % block
    if pad:
        x = torch.cat([x, x.new_zeros(pad)])
    code = NF4.to(x.device)
    mids = (code[1:] + code[:-1]) / 2
    out = torch.empty_like(x)
    for i in range(0, x.numel(), chunk):
        b = x[i:i + chunk].view(-1, block)
        amax = b.abs().amax(1, keepdim=True).clamp_min(1e-12)
        idx = torch.bucketize(b / amax, mids)
        out[i:i + chunk] = (code[idx] * amax).reshape(-1)
    return out[:w.numel()].view(shape).to(dt)


@torch.no_grad()
def int8_roundtrip(w):
    x = w.float().reshape(w.shape[0], -1)
    s = x.abs().amax(1, keepdim=True).clamp_min(1e-12) / 127.0
    return (torch.round(x / s).clamp(-127, 127) * s).view(w.shape).to(w.dtype)


def apply(w, kind):
    if kind is None or w.dim() < 2:
        return w
    return {"nf4": nf4_roundtrip, "int8": int8_roundtrip}[kind](w)
