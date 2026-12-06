"""Causal language signal from a learned table of token log-odds."""
import torch


def causal_language_gate(idx, log_odds, window=32, divisor=4.0, bos_id=65535):
    # Every output uses only tokens up to and including the current input,
    # and never carries evidence across a document's BOS.
    evidence = log_odds[idx].float()
    B, T = idx.shape
    pos = torch.arange(T, device=idx.device).expand(B, T)
    starts = torch.where(idx == bos_id, pos + 1, torch.zeros_like(pos))
    starts = torch.cummax(starts, dim=1).values
    starts = torch.maximum(starts, (pos - window + 1).clamp_min(0))
    prefix = torch.cat([torch.zeros(B, 1, device=idx.device), evidence.cumsum(dim=1)], dim=1)
    total = prefix[:, 1:] - prefix.gather(1, starts)
    return torch.sigmoid(total / divisor)
