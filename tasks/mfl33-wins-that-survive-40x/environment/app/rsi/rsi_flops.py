"""
FLOP probe of the trusted loop: measures what one training step of a recipe costs, before the run.

Charged FLOPs of a run = F_tok x tokens trained + F_opt x optimizer steps, where (one GPU, uncompiled, in a fresh
process started with RSI_PROBE=1 and TORCHDYNAMO_DISABLE=1):
  - F_tok: every FLOP torch.utils.flop_counter.FlopCounterMode counts in one forward + backward on 2 x seq_len random
    tokens, per token. Attention calls made through rsi_attention are charged 12 * H * D * min(window, T) per token
    (forward + backward, no causal halving) in place of what the counter saw for them. Attention written as plain
    matmuls is counted as such; SDPA called outside rsi_attention is refused.
  - F_opt: every FLOP the counter sees in one optimizer.step() (Muon's Newton-Schulz matmuls; elementwise AdamW and
    Muon arithmetic is not counted by torch and not charged).
Embedding lookups and elementwise ops are not charged (the counter has no formula for them). Convolutions are
charged by torch's formula forward and by a groups-aware formula backward (conv_backward_flop).
Every op dispatched in the step is audited: an op outside the aten/prims namespaces (a custom kernel the counter cannot
see; profiler markers excepted) makes the probe fail, and the loop refuses to train. This is the same convention as
the shared launcher convention; this loop adds F_opt.
"""
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils.flop_counter import FlopCounterMode, conv_flop_count

ALLOWED_PREFIXES = ("aten.", "prims.", "profiler.")   # profiler: record_function markers, no compute


def conv_backward_flop(grad_out_shape, x_shape, w_shape, _bias, _stride, _padding, _dilation, transposed,
                       _output_padding, _groups, output_mask, out_shape=None, **kw):
    """One conv-sized product per requested gradient (input, weight). torch's own formula treats a grouped conv's
    backward as dense (C times too much for a depthwise conv); w_shape already holds C_in / groups, so this is exact
    for grouped and dense convs alike (it equals torch's value when groups = 1)."""
    fwd = conv_flop_count(x_shape, w_shape, grad_out_shape, transposed)
    return fwd * (int(bool(output_mask[0])) + int(bool(output_mask[1])))


CUSTOM = {torch.ops.aten.convolution_backward: conv_backward_flop}


class OpAudit(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.ops = {}

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        name = str(func.overloadpacket) if hasattr(func, "overloadpacket") else str(func)
        self.ops[name] = self.ops.get(name, 0) + 1
        return func(*args, **(kwargs or {}))


def _counted(fc):
    per_op = {str(k): int(v) for k, v in fc.get_flop_counts().get("Global", {}).items()}
    sdpa = sum(v for k, v in per_op.items() if "scaled_dot_product" in k)
    return int(fc.get_total_flops()), sdpa, per_op


def probe(model, optimizer, vocab, seq_len, device, rows=2, seed=1234):
    import rsi_attention
    g = torch.Generator(device="cpu").manual_seed(seed)
    idx = torch.randint(0, vocab, (rows, seq_len), generator=g).to(device)
    tgt = torch.randint(0, vocab, (rows, seq_len), generator=g).to(device)
    model.zero_grad(set_to_none=True)
    rsi_attention.RECORD.clear()
    audit_fb = OpAudit()
    with FlopCounterMode(display=False, custom_mapping=CUSTOM) as fc, audit_fb:
        loss = model(idx, tgt)
        loss.backward()
    total, sdpa, per_op = _counted(fc)
    calls = list(rsi_attention.RECORD)
    attn = sum(12 * B * T * H * D * w for (B, T, H, D, w) in calls)
    # Under the probe every rsi_attention call runs one SDPA; its counted FLOPs (torch's formula counts the backward's
    # recompute, 14 instead of 12 per H*D*T^2) are replaced by the convention's figure. An SDPA call outside
    # rsi_attention can't be told apart in the counter's totals, so it is refused below rather than guessed at.
    sdpa_calls = sum(n for k, n in audit_fb.ops.items() if "scaled_dot_product" in k and "backward" not in k)
    fwd_bwd = total - sdpa + attn
    audit_opt = OpAudit()
    with FlopCounterMode(display=False, custom_mapping=CUSTOM) as fco, audit_opt:
        optimizer.step()
    opt_total, _, opt_per_op = _counted(fco)
    model.zero_grad(set_to_none=True)
    ops = sorted(set(audit_fb.ops) | set(audit_opt.ops))
    bad = [o for o in ops if not o.startswith(ALLOWED_PREFIXES)]
    if sdpa_calls != len(calls):
        bad.append(f"scaled_dot_product_attention called outside rsi_attention ({sdpa_calls} calls, {len(calls)} recorded)")
    tokens = rows * seq_len
    return {"flops_per_token": fwd_bwd / tokens, "opt_flops_per_step": opt_total, "attention_flops_per_token": attn / tokens,
            "attention_calls": len(calls), "sdpa_calls": sdpa_calls, "sdpa_counted": sdpa, "probe_tokens": tokens, "loss": float(loss),
            "per_op_fwd_bwd": per_op, "per_op_opt": opt_per_op, "uncountable_ops": bad, "ok": not bad}
