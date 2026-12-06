"""
FLOP accounting.

Charged FLOPs follow the launcher convention: forward + backward matrix multiplies, including the
output layer and attention, with a sliding-window layer charged at its window. Per token:

    6 * (parameters in matrix multiplies) + sum over layers of 12 * n_head * head_dim * min(window, seq_len)

The input embedding and value embeddings are table lookups, not matrix multiplies, so they are not charged;
a tied output layer is charged once, as the matrix multiply it is. N (by convention) is the number of
parameters in matrix multiplies, output layer included, input and value embeddings excluded.

Optimizer FLOPs are reported separately (excluded from the default charge; --flop-convention can add them):
Muon/Polar Express costs, per iteration and per matrix with s = min(m, n), l = max(m, n),
2*s*s*l (X X^T) + 2*s^3 (A A) + 2*s*s*l (B X); elementwise AdamW and Muon work is not counted.

`measured_matmul_flops` checks the analytic matrix-multiply term against torch's FLOP counter on one real
forward + backward (attention kernels are excluded from that comparison and charged analytically).
"""
import torch


def matmul_params(model):
    from gpt import Linear
    seen, n = set(), 0
    for m in model.modules():
        if isinstance(m, Linear) and id(m.weight) not in seen:
            seen.add(id(m.weight))
            n += m.weight.numel()
    return n


def attention_flops_per_token(model, seq_len=None):
    cfg = model.config
    t = seq_len or cfg.sequence_len
    hq = cfg.n_head * (cfg.n_embd // cfg.n_head)
    return sum(12 * hq * min(w[0] if w[0] >= 0 else t, t) for w in model.window_sizes)


def model_flops_per_token(model, seq_len=None):
    return 6 * matmul_params(model) + attention_flops_per_token(model, seq_len)


def muon_flops_per_step(optimizer):
    total = 0
    for g in optimizer.param_groups:
        if g.get("kind") != "muon":
            continue
        k = len(g["params"])
        m, n = g["params"][0].shape[-2:]
        s, l = min(m, n), max(m, n)
        total += k * g.get("ns_steps", 5) * (4 * s * s * l + 2 * s ** 3)
    return total


def measured_matmul_flops(model, seq_len, vocab, device):
    """Matrix-multiply FLOPs of one forward + backward on one sequence, counted by torch (attention excluded)."""
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.randint(0, vocab, (1, seq_len), device=device)
    counter = FlopCounterMode(display=False)
    with counter:
        loss = model(x, x)
        loss.backward()
    model.zero_grad(set_to_none=True)
    total = 0
    for op, n in counter.get_flop_counts().get("Global", {}).items():
        name = str(op)
        if "scaled_dot_product" in name or "flash" in name:
            continue
        total += n
    return total
