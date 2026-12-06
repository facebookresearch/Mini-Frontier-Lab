"""Original bounded-logit-memory linear cross entropy for the shipped starter.

Only a token chunk of vocabulary logits exists at once, in forward and backward.
The backward computes exact dense-softmax first derivatives; it does not support
higher derivatives. No vocabulary sampling or target truncation is performed.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


class _LinearCrossEntropy(torch.autograd.Function):
    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size):
        if hidden.ndim != 2 or weight.ndim != 2 or labels.ndim != 1:
            raise ValueError("Expected hidden [tokens, hidden], weight [vocab, hidden], labels [tokens]")
        if hidden.shape[0] != labels.shape[0] or hidden.shape[1] != weight.shape[1]:
            raise ValueError("Linear CE shape mismatch")
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        ctx.hidden_dtype, ctx.weight_dtype = hidden.dtype, weight.dtype
        # Save the actual linear compute tensors. Autocast is not active when
        # custom backward runs; retaining FP32 inputs from an autocast forward
        # would silently recompute different logits. FSDP's BF16 parameters
        # already have this dtype, so this creates no extra weight copy there.
        if torch.is_autocast_enabled(hidden.device.type):
            dtype = torch.get_autocast_dtype(hidden.device.type)
            hidden, weight = hidden.to(dtype), weight.to(dtype)
        elif hidden.dtype != weight.dtype:
            raise ValueError("Linear CE input and weight dtypes differ outside autocast")
        work = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        losses = torch.zeros(labels.shape, device=hidden.device, dtype=work)
        for start in range(0, labels.numel(), chunk_size):
            end = min(start + chunk_size, labels.numel())
            logits = F.linear(hidden[start:end], weight).to(work)
            losses[start:end] = F.cross_entropy(logits, labels[start:end], ignore_index=-100, reduction="none")
        ctx.save_for_backward(hidden, weight, labels)
        ctx.chunk_size = chunk_size
        ctx.mark_non_differentiable(losses)
        return losses.sum(), losses

    @staticmethod
    def backward(ctx, grad_sum, grad_losses):
        hidden, weight, labels = ctx.saved_tensors
        work = torch.float64 if hidden.dtype == torch.float64 else torch.float32
        grad_hidden = torch.zeros_like(hidden) if ctx.needs_input_grad[0] else None
        grad_weight = torch.zeros_like(weight, dtype=work) if ctx.needs_input_grad[1] else None
        # Keeping a full FP32 weight copy here would double the largest parameter's
        # memory. Use the parameter's compute dtype for products, accumulate dW in
        # FP32, and convert only the token-sized product/result.
        for start in range(0, labels.numel(), ctx.chunk_size):
            end = min(start + ctx.chunk_size, labels.numel())
            h = hidden[start:end]
            target = labels[start:end]
            logits = F.linear(h, weight).to(work)
            delta = torch.softmax(logits, dim=-1)
            valid = target.ne(-100)
            safe_target = target.masked_fill(~valid, 0)
            delta.scatter_add_(1, safe_target[:, None], -valid.to(work)[:, None])
            delta.mul_(valid[:, None]).mul_(grad_sum.to(work))
            # Autocast backward is not implicit. Match the forward linear input
            # dtype explicitly; the softmax itself was evaluated in FP32.
            compute_delta = delta.to(h.dtype)
            if grad_hidden is not None:
                grad_hidden[start:end] = (compute_delta @ weight).to(hidden.dtype)
            if grad_weight is not None:
                grad_weight.add_((compute_delta.transpose(0, 1) @ h).to(work))
        return (None if grad_hidden is None else grad_hidden.to(ctx.hidden_dtype),
                None if grad_weight is None else grad_weight.to(ctx.weight_dtype), None, None)


def linear_cross_entropy(hidden, weight, labels, chunk_size=128):
    """Return sum CE and detached per-position CE; labels align with hidden."""
    return _LinearCrossEntropy.apply(hidden.reshape(-1, hidden.shape[-1]), weight,
                                     labels.reshape(-1), int(chunk_size))


@torch.no_grad()
def linear_token_nll(hidden, weight, labels, chunk_size=128):
    return linear_cross_entropy(hidden, weight, labels, chunk_size)[1]


def halting_loss(halt_logits, deep_nll, shallow_nll, labels, threshold=0.01):
    """Sum BCE over supervised positions; labels are detached lookahead gains."""
    mask = labels.reshape(-1).ne(-100)
    logits = halt_logits.reshape(-1)
    target = (shallow_nll - deep_nll > threshold).to(logits.dtype).detach()
    if logits.numel() != labels.numel():
        raise ValueError("Halting logits must align with next-token loss positions")
    loss = F.binary_cross_entropy_with_logits(logits.float(), target.float(), reduction="none")
    return (loss * mask).sum(), (target.bool() & mask).sum()
