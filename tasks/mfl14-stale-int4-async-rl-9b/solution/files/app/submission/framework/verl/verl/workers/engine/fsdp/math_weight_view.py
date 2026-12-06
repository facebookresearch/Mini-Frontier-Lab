"""Two forward passes used on disjoint microbatches: sampler numerics and serving numerics.

Each update averages gradients from *both* views of the same master parameters.
This flag is process local. The FSDP engine sets it before forward and leaves it
unchanged through backward, including activation checkpoint recomputation.
"""
import types
import torch
import torch.nn.functional as F
from verl.workers.rollout.vllm_rollout.lowprec import int4_fake_quant

rounded = False
round_fraction = 1.0

class RoundSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, w, name):
        q = int4_fake_quant(name, w)
        # Both views are computed in BF16, with a straight-through derivative.
        return q if round_fraction == 1. else torch.lerp(w, q, round_fraction)

    @staticmethod
    def backward(ctx, grad):
        return grad, None

def linear(self, x):
    w = RoundSTE.apply(self.weight, self._math_weight_name) if rounded else self.weight
    return F.linear(x, w, self.bias)

def install(module):
    count = 0
    for name, layer in module.named_modules():
        if type(layer) is not torch.nn.Linear:
            continue
        weight_name = name + ".weight"
        probe = torch.empty(tuple(layer.weight.shape), device="meta", dtype=torch.bfloat16)
        if int4_fake_quant(weight_name, probe) is probe:
            continue
        layer._math_weight_name = weight_name
        layer.forward = types.MethodType(linear, layer)
        count += 1
    if not count:
        raise RuntimeError("No actor projections match the pinned weight rounding rule")
    return count
