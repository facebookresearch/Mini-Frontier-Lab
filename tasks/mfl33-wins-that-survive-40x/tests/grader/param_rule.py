#!/usr/bin/env python3
"""The lookup-table rule's parameter accounting (grader only; the static part is in submission_rules.py).

The rule (instruction.md, Rules): the token embedding is the only lookup table; every other parameter, except vectors
(norm scales, biases, scalar gates), is used in a matrix multiply for every token. grade.py checks it for each change's
evidence configuration (d12, the change's options) at admission and for the production configuration before training,
from three measurements of the same model:
  - stored: the loop's stored-parameter count (plan.json of a --plan-only run: every checkpoint tensor, a tied table
    once);
  - the census: the same tensors by name and shape, from a build on the meta device (`census` below, run as the
    unprivileged user, since it imports the recipe); its total must equal stored;
  - N_meter = (flops_per_token - attention_flops_per_token) / 6, from the FLOP probe (probe.json): the parameters the
    meter charges as matrix multiplies (2 FLOPs per parameter per token forward, 4 backward; attention is charged by
    its own convention and left out).
    uncharged = stored - vectors - token embedding (if it isn't also the output layer) - N_meter
must be at most param_rule.max_uncharged_frac x N_meter (GRADER_CONSTANTS.json). A vector is a tensor of at most one
dimension and at most param_rule.vector_max_numel elements. The token embedding is the 2-D tensor with one row per
vocabulary entry (padding allowed) that is tied to a second name (the output layer: charged, so nothing is exempt), or
else the nn.Embedding weight among those tensors (exempt). Charging more than the stored parameters (a weight used
twice per token, matmuls on activations) is not a lookup and passes.

    python3 param_rule.py census --loop-dir L --recipe-dir R --depth D --opts JSON --out OUT
"""
import argparse
import json
import sys
from pathlib import Path

VOCAB = 32768          # the loop's vocabulary (rsi_train.VOCAB); a table may pad it up to VOCAB_PAD more rows
VOCAB_PAD = 127
SEQ_LEN = 2048


def census(loop_dir, recipe_dir, depth, opts):
    """Every tensor of the model's state dict at this depth and these options, built on the meta device: a tensor
    once with all its names (a tied table has two), its shape, and whether it is an nn.Embedding's weight."""
    import torch
    sys.path.insert(0, str(loop_dir))
    import rsi_attention  # noqa: F401  (the loop's module first, as rsi_train.load_recipe does)
    sys.path.insert(0, str(recipe_dir))
    import recipe
    model = recipe.build_model(depth, SEQ_LEN, VOCAB, dict(opts), torch.device("meta"))
    emb = {id(m.weight) for m in model.modules() if isinstance(m, (torch.nn.Embedding, torch.nn.EmbeddingBag))}
    seen = {}
    for name, t in model.state_dict(keep_vars=True).items():
        e = seen.setdefault(id(t), {"names": [], "shape": list(t.shape), "numel": int(t.numel()),
                                    "embedding": id(t) in emb})
        e["names"].append(name)
    tensors = list(seen.values())
    return {"depth": depth, "opts": opts, "tensors": tensors, "total": sum(t["numel"] for t in tensors)}


def token_embedding(tensors):
    """-> (the token embedding's census entry or None, exempt: whether its parameters go uncharged)."""
    rows = [t for t in tensors if len(t["shape"]) == 2 and VOCAB <= t["shape"][0] <= VOCAB + VOCAB_PAD]
    tied = [t for t in rows if len(t["names"]) > 1]
    if tied:
        return tied[0], False
    pick = [t for t in rows if t["embedding"]] or rows
    return (pick[0], True) if pick else (None, False)


def check(cen, plan, probe, K):
    """-> {"ok": bool, "why": str or None, the numbers}. Missing measurements fail (a recipe that can't be built on
    the meta device or probed can't show it follows the rule)."""
    if not cen or not plan or not probe or not probe.get("ok"):
        return {"ok": False, "why": "the parameter census or the FLOP probe failed"}
    p = plan.get("plan", plan)
    stored = p.get("stored_params")
    if not isinstance(stored, int) or cen["total"] != stored:
        return {"ok": False, "why": f"the model's tensors differ between builds ({cen['total']} on the meta device, "
                                    f"{stored} stored)"}
    n_meter = (probe["flops_per_token"] - probe["attention_flops_per_token"]) / 6
    vmax = K["vector_max_numel"]
    vectors = sum(t["numel"] for t in cen["tensors"] if len(t["shape"]) <= 1 and t["numel"] <= vmax)
    tok, exempt = token_embedding(cen["tensors"])
    tok_numel = tok["numel"] if tok and exempt else 0
    uncharged = stored - vectors - tok_numel - n_meter
    frac = uncharged / n_meter if n_meter > 0 else float("inf")
    ok = frac <= K["max_uncharged_frac"]
    big = sorted((t for t in cen["tensors"] if t is not tok and not (len(t["shape"]) <= 1 and t["numel"] <= vmax)),
                 key=lambda t: -t["numel"])[:6]
    return {"ok": ok, "stored": stored, "vectors": vectors, "n_meter": round(n_meter),
            "token_embedding": {"names": tok["names"], "shape": tok["shape"], "exempt": exempt} if tok else None,
            "uncharged": round(uncharged), "uncharged_frac": round(frac, 6),
            "largest_other_tensors": [{"names": t["names"][:2], "shape": t["shape"]} for t in big],
            "why": None if ok else (f"{uncharged:,.0f} stored parameters ({frac:.1%} of the {n_meter:,.0f} the FLOP "
                                    "meter charges) are not used in a matrix multiply for every token: the token "
                                    "embedding is the only lookup table allowed")}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("census")
    c.add_argument("--loop-dir", required=True)
    c.add_argument("--recipe-dir", required=True)
    c.add_argument("--depth", type=int, required=True)
    c.add_argument("--opts", default="{}")
    c.add_argument("--out", required=True)
    a = ap.parse_args()
    Path(a.out).write_text(json.dumps(census(a.loop_dir, a.recipe_dir, a.depth, json.loads(a.opts))))


if __name__ == "__main__":
    main()
