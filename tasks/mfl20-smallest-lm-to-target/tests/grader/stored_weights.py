#!/usr/bin/env python3
"""Brief-89 grader pieces: stored-weight count P, forward FLOPs per token at context 2048 (G3), family check (G2).

The dense-decoder family is the set of GPTConfig values accepted by FAMILY_RULES below, instantiated with the
pinned gpt.py. A submission is (config.json, weights); the weights must load into the family model with
strict=True, every tensor at the family shape. P therefore depends on the configuration only, never on the dtype
or on how a submission packs its tensors.

P counts every tensor the forward pass reads: parameters and buffers, persistent or not, plus anything regenerated
from a seed; a tied matrix once. Convention (Oct 28): closed-form tables that are a pure function of
the declared configuration (RoPE cos/sin) are not stored weights, because a forward pass can recompute them without
storing anything; counting them would make P depend on a caching choice. They are listed, and P_incl_closed_form is
reported alongside P (+2 * 2 * sequence_len * head_dim / 2 elements, e.g. +524,288 at head_dim 128, context 2048).

    python3 stored_weights.py --config config.json            # P, F_2048, G2/G3 verdicts as JSON
    python3 stored_weights.py --width 768 --depth 12          # starter shape, for planning
"""
import argparse
import json
import sys
from dataclasses import asdict, fields
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))                 # the pinned family (gpt.py) sits beside this file in tests/grader
sys.path.insert(1, str(HERE.parent / "trainer"))
import torch  # noqa: E402
from gpt import GPT, GPTConfig, config_for_depth  # noqa: E402

CONTEXT = 2048
VOCAB = 32768
CLOSED_FORM_BUFFERS = {"cos", "sin"}   # RoPE tables: function of (position, head_dim, rope_base) only

# Family rules (G2): value / bigram / hash embeddings are excluded; any other switch of the pinned model is allowed.
FAMILY_RULES = {
    "vocab_size": lambda v: v == VOCAB,
    "sequence_len": lambda v: v >= CONTEXT,
    "value_embeds": lambda v: v is False,
    "n_layer": lambda v: 1 <= v <= 256,
    "n_embd": lambda v: v >= 64,
    "mlp": lambda v: v in ("relu2", "swiglu"),
    "window_pattern": lambda v: set(v.upper()) <= {"S", "L"},
}


def build_meta(cfg):
    with torch.device("meta"):
        return GPT(cfg)


def stored_weights(cfg):
    """P: unique parameter and buffer tensors of the family model, tied matrices once, closed-form tables excluded."""
    model = build_meta(cfg)
    seen, counted, excluded = set(), {}, {}
    for name, t in list(model.named_parameters(remove_duplicate=False)) + list(model.named_buffers(remove_duplicate=False)):
        if id(t) in seen:
            continue
        seen.add(id(t))
        if name.split(".")[-1] in CLOSED_FORM_BUFFERS:
            excluded[name] = t.numel()
        else:
            counted[name] = t.numel()
    groups = {}
    for name, n in counted.items():
        g = "embedding_tied" if (cfg.tie_embeddings and name == "transformer.wte.weight") else name.split(".")[0] + (
            "." + name.split(".")[1] if name.startswith("transformer.") else "")
        if name.startswith("transformer.h."):
            g = "blocks"
        groups[g] = groups.get(g, 0) + n
    return {"P": sum(counted.values()), "groups": groups, "excluded_closed_form": excluded,
            "padded_vocab": model.padded_vocab_size}


def forward_flops_2048(cfg):
    """G3 convention: forward FLOPs per token at context 2048 with full (non-causal) attention in every layer,
    windows ignored: 2 x every matmul weight the forward reads (head included) + 4 * n_layer * d_attn * 2048."""
    model = build_meta(cfg)
    from gpt import Linear
    matmul = 0
    seen = set()
    for m in model.modules():
        if isinstance(m, Linear) and id(m.weight) not in seen:
            seen.add(id(m.weight))
            matmul += m.weight.numel()
    if cfg.tie_embeddings and id(model.lm_head.weight) in seen:
        pass  # the tied head is a matmul in the forward; counted once above as a Linear weight
    d_attn = cfg.n_head * (cfg.n_embd // cfg.n_head)
    attn = 4 * cfg.n_layer * d_attn * CONTEXT
    return {"F_2048": 2 * matmul + attn, "matmul_weights": matmul, "attention": attn}


def family_check(cfg, state_dict=None):
    problems = [f"{k}={getattr(cfg, k)!r}" for k, ok in FAMILY_RULES.items() if not ok(getattr(cfg, k))]
    if cfg.n_embd % cfg.n_head or cfg.n_head % cfg.n_kv_head:
        problems.append("heads must divide width and kv heads must divide heads")
    if state_dict is not None:
        model = build_meta(cfg)
        want = {k: tuple(v.shape) for k, v in model.state_dict().items()}
        got = {k: tuple(v.shape) for k, v in state_dict.items()}
        if cfg.tie_embeddings and "lm_head.weight" in state_dict and "transformer.wte.weight" in state_dict \
                and not torch.equal(state_dict["lm_head.weight"], state_dict["transformer.wte.weight"]):
            problems.append("tie_embeddings is set but lm_head.weight differs from transformer.wte.weight")
        if cfg.tie_embeddings:
            want.pop("lm_head.weight", None)
            got.pop("lm_head.weight", None)
        missing, extra = sorted(set(want) - set(got)), sorted(set(got) - set(want))
        bad = sorted(k for k in set(want) & set(got) if want[k] != got[k])
        if missing or extra or bad:
            problems.append(f"state dict mismatch: missing {missing[:5]}, extra {extra[:5]}, shape {bad[:5]}")
    return problems


def report(cfg, state_dict=None):
    sw, fl = stored_weights(cfg), forward_flops_2048(cfg)
    g2 = family_check(cfg, state_dict)
    return {"config": asdict(cfg), "P": sw["P"], "P_incl_closed_form": sw["P"] + sum(sw["excluded_closed_form"].values()),
            "P_groups": sw["groups"], "excluded_closed_form": sw["excluded_closed_form"],
            "F_2048": fl["F_2048"], "F_over_P": round(fl["F_2048"] / sw["P"], 4),
            "G2_pass": not g2, "G2_problems": g2, "G3_pass": fl["F_2048"] <= 4 * sw["P"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", help="config.json of a submission (GPTConfig fields)")
    ap.add_argument("--weights", help="optional .pt or .safetensors state dict, checked against the family shapes")
    ap.add_argument("--preset", default="starter")
    ap.add_argument("--width", type=int, default=0)
    ap.add_argument("--depth", type=int, default=12)
    ap.add_argument("--head-dim", type=int, default=128)
    a = ap.parse_args()
    if a.config:
        raw = json.loads(Path(a.config).read_text())
        names = {f.name for f in fields(GPTConfig)}
        unknown = sorted(set(raw) - names)
        if unknown:
            print(json.dumps({"G2_pass": False, "G2_problems": [f"unknown config fields {unknown}"]}))
            return 1
        cfg = GPTConfig(**raw)
    else:
        cfg = config_for_depth(a.preset, a.depth, head_dim=a.head_dim, vocab=VOCAB, width=a.width)
    sd = None
    if a.weights:
        if a.weights.endswith(".safetensors"):
            from safetensors.torch import load_file
            sd = load_file(a.weights, device="cpu")
        else:
            ck = torch.load(a.weights, map_location="cpu", weights_only=False)
            sd = ck.get("state_dict", ck)
    print(json.dumps(report(cfg, sd), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
