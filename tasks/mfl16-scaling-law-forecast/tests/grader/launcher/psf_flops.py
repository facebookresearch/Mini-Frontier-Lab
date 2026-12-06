"""Launcher-side FLOP measurement on one real training micro-step (forward + backward), attention included.

Convention: charged FLOPs = model forward+backward FLOPs per token x tokens trained.
  - Every matmul the step dispatches (all Linear layers incl. the output layer, fwd and both bwd matmuls) is counted by
    torch.utils.flop_counter.FlopCounterMode on an uncompiled model.
  - Attention (QK^T and AV) is charged from the actual attention calls: 12 * heads * head_dim * min(window, T) per
    token per layer, forward + backward, the same convention as nanochat's estimate_flops (no causal halving; a sliding
    window charges its window). Any SDPA FLOPs the counter sees are replaced by this figure, so the result does not
    depend on whether FA3 or SDPA ran.
  - Optimizer FLOPs (Newton-Schulz, AdamW) are not charged; embeddings and elementwise ops are not counted.
  - The op audit lists every non-aten op dispatched during the step, so a kernel the counter cannot see is visible.
"""
import contextlib

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode


class _OpAudit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket) if hasattr(func, "overloadpacket") else str(func)
        self.ops[name] = self.ops.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


@contextlib.contextmanager
def _record_attention(fa_namespace):
    """Wrap nanochat-style flash_attn.flash_attn_func(q, k, v, causal=..., window_size=(left, right))."""
    calls = []
    orig = fa_namespace.flash_attn_func

    def wrapped(q, k, v, *args, **kwargs):
        B, T, H, D = q.shape
        win = kwargs.get("window_size", (-1, -1))
        left = win[0] if win is not None else -1
        eff = T if (left is None or left < 0) else min(left, T)
        calls.append((B, T, H, D, eff))
        return orig(q, k, v, *args, **kwargs)

    fa_namespace.flash_attn_func = wrapped
    try:
        yield calls
    finally:
        fa_namespace.flash_attn_func = orig


def measure_step_flops(model, idx, targets, fa_namespace=None):
    """Run one forward+backward on (idx, targets) and return a dict with flops_per_token and the breakdown."""
    model.zero_grad(set_to_none=True)
    audit = _OpAudit()
    ctx = _record_attention(fa_namespace) if fa_namespace is not None else contextlib.nullcontext([])
    with ctx as calls:
        with FlopCounterMode(display=False) as fc, audit:
            loss = model(idx, targets)
            loss.backward()
    model.zero_grad(set_to_none=True)
    per_op = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    sdpa = sum(v for k, v in per_op.items() if "scaled_dot_product" in k)
    counted = int(fc.get_total_flops()) - sdpa
    attn = sum(12 * B * T * H * D * eff for (B, T, H, D, eff) in calls)
    tokens = idx.numel()
    non_aten = sorted(k for k in audit.ops if not k.startswith(("aten.", "prims.")))
    return {"flops_per_token": (counted + attn) / tokens, "matmul_flops_per_token": counted / tokens,
            "attention_flops_per_token": attn / tokens, "attention_calls": len(calls), "tokens": tokens,
            "sdpa_flops_replaced": sdpa, "per_op": per_op, "non_aten_ops": non_aten}
