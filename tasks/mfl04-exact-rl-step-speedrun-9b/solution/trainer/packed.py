"""Join projections that read the same input. The named checkpoint tensors are disjoint views of these weights."""
import torch
import torch.nn as nn


def _join(mod, new, names, interleave=False):
    layers = [getattr(mod, name) for name in names]
    assert all(layer.bias is None for layer in layers)
    weights = [layer.weight.detach() for layer in layers]
    w = (torch.stack(weights, dim=1).flatten(0, 1) if interleave else torch.cat(weights))
    with torch.device("meta"):
        joint = nn.Linear(w.shape[1], w.shape[0], bias=False)
    joint.weight = nn.Parameter(w)
    setattr(mod, new, joint)
    for name in names:
        delattr(mod, name)
    start = 0
    for i, (name, weight) in enumerate(zip(names, weights)):
        rows = slice(i, None, len(names)) if interleave else slice(start, start + weight.shape[0])
        yield name + ".weight", new + ".weight", rows
        start += weight.shape[0]


def install(model):
    parts = {}
    for i, layer in enumerate(model.layers):
        root = f"model.language_model.layers.{i}."
        groups = [(layer.mlp, "mlp.", "gate_up", ("gate_proj", "up_proj"), True)]
        if layer.layer_type == "linear_attention":
            groups.append((layer.linear_attn,"linear_attn.","mixed",
                           ("in_proj_qkv","in_proj_b","in_proj_a","in_proj_z"),False))
        else:
            groups.append((layer.self_attn, "self_attn.", "qgkv", ("q_proj", "k_proj", "v_proj"), False))
        for mod, prefix, new, old, interleave in groups:
            for name, param, rows in _join(mod, new, old, interleave):
                parts[root + prefix + name] = (root + prefix + param, rows)
    return parts
