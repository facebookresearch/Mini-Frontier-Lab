"""Admissibility checks (grader stage 1), run before any splice scoring.

Public batch (shipped to the agent): `public_batch/tokens.npy` + `offsets.npy` (4 sequences x 256 tokens, BOS
first; a byte-exact subset of the validated 4 x 1,024 batch) and `public_batch/acts/layer_NN.safetensors` holding
"acts" [1024, 6656] bf16, computed by the grader's runtime at site NN. The submission ships, per layer,
`public_codes/layer_NN.safetensors` with "indices" [1024, K] int32 and "values" [1024, K] float32: the codes its
*training-time* dictionary gives for those exact activations
(K = k for TopK; for ReLU / JumpReLU the K largest codes, zero-padded, K <= 512).

Checks per layer:
  1. whitelist load (sae_io.load_dictionary);
  2. round trip: per-token active-set overlap between the grader's fp32 encode and the shipped codes, mean >= 0.99,
     and relative reconstruction difference ||dec(shipped) - dec(grader)|| / ||dec(grader)|| < 1e-3 (median token);
  3. dtype invariance: encode with bf16-rounded vs fp32 dictionary weights, mean overlap >= 0.99;
  4. codes >= 0 and per-token L0 on the public batch <= the declared cap (reported; the real gate is on hidden tokens);
  5. distinct decoder directions: share of rows with a near-duplicate (cosine > 0.99) <= 0.1%.
The site check (FVU at n-1, n, n+1 on hidden tokens) runs in the splice stage, where the activations already exist.
"""
from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .sae_io import AdmissionError, Dictionary, load_dictionary

OVERLAP_MIN = 0.99
RECON_REL_MAX = 1e-3
DUP_COS = 0.99
DUP_SHARE_MAX = 1e-3


def overlap_rows(idx_a, val_a, idx_b, val_b) -> torch.Tensor:
    """Per-token |A ∩ B| / max(|A|, |B|, 1) for active (value > 0) latents, vectorised via a dense mask."""
    n = idx_a.shape[0]
    M = int(max(idx_a.max(), idx_b.max())) + 1
    A = torch.zeros(n, M, dtype=torch.bool, device=idx_a.device)
    B = torch.zeros_like(A)
    A.scatter_(1, idx_a.long(), val_a > 0)
    B.scatter_(1, idx_b.long(), val_b > 0)
    inter = (A & B).sum(1).float()
    return inter / torch.maximum(torch.maximum(A.sum(1), B.sum(1)).float(), torch.ones(n, device=A.device))


def decode_sparse(D: Dictionary, idx: torch.Tensor, val: torch.Tensor) -> torch.Tensor:
    return (val.float().unsqueeze(-1) * D.W_dec[idx.long()]).sum(1) + D.b_dec


def check_layer(sub_dir: Path, public_dir: Path, layer: int, device="cpu", l0_cap: int = 64) -> dict:
    D = load_dictionary(sub_dir / f"layer_{layer:02d}", expect_layer=layer).to(device)
    with safe_open(str(public_dir / "acts" / f"layer_{layer:02d}.safetensors"), "pt", device=str(device)) as f:
        acts = f.get_tensor("acts")
    codes_file = sub_dir / "public_codes" / f"layer_{layer:02d}.safetensors"
    if not codes_file.exists():
        raise AdmissionError(f"missing {codes_file}")
    with safe_open(str(codes_file), "pt", device=str(device)) as f:
        if set(f.keys()) != {"indices", "values"}:
            raise AdmissionError(f"{codes_file}: tensors {sorted(f.keys())}")
        s_idx, s_val = f.get_tensor("indices"), f.get_tensor("values")
    if s_idx.shape[0] != acts.shape[0] or s_idx.shape != s_val.shape or s_idx.shape[1] > 512:
        raise AdmissionError(f"{codes_file}: shapes {tuple(s_idx.shape)} / {tuple(s_val.shape)} vs {acts.shape[0]} tokens")
    if (s_val < 0).any() or not torch.isfinite(s_val).all() or (s_idx < 0).any() or (s_idx >= D.d_sae).any():
        raise AdmissionError(f"{codes_file}: negative/non-finite values or out-of-range indices")
    K = s_idx.shape[1]
    g_val, g_idx = D.encode_sparse(acts.float(), cap=K)
    ov = overlap_rows(g_idx, g_val, s_idx, s_val)
    rec_g = decode_sparse(D, g_idx, g_val)
    rec_s = decode_sparse(D, s_idx, s_val)
    rel = (rec_s - rec_g).norm(dim=-1) / rec_g.norm(dim=-1).clamp_min(1e-12)
    # dtype invariance: the same dictionary with bf16-rounded weights must give (almost) the same active sets
    Db = Dictionary(D.layer, D.act, D.k, *(None if t is None else t.to(torch.bfloat16).float()
                                           for t in (D.W_enc, D.b_enc, D.W_dec, D.b_dec, D.threshold)))
    p_val, p_idx = Db.encode_sparse(acts.float(), cap=K)
    dtype_ov = overlap_rows(p_idx, p_val, g_idx, g_val)
    l0 = (D.encode_dense(acts.float()) > 0).sum(-1)
    W = D.W_dec / D.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    perm = torch.randperm(W.shape[0], generator=torch.Generator(device=device).manual_seed(7), device=device)[:4096]
    cos = W[perm] @ W.t()
    cos[torch.arange(perm.shape[0], device=device), perm] = -1.0        # exclude each row's own entry
    top = cos.max(dim=-1).values
    dup_share = float((top > DUP_COS).float().mean())
    res = {"layer": layer, "act": D.act, "d_sae": D.d_sae, "k": D.k, "public_tokens": int(acts.shape[0]),
           "overlap_mean": float(ov.mean()), "overlap_min": float(ov.min()),
           "recon_rel_median": float(rel.median()), "recon_rel_p99": float(rel.quantile(0.99)),
           "dtype_overlap_mean": float(dtype_ov.mean()), "public_l0_mean": float(l0.float().mean()),
           "public_l0_p99": float(l0.float().quantile(0.99)), "near_duplicate_share": dup_share}
    res["pass"] = (res["overlap_mean"] >= OVERLAP_MIN and res["recon_rel_median"] < RECON_REL_MAX and
                   res["dtype_overlap_mean"] >= OVERLAP_MIN and dup_share <= DUP_SHARE_MAX)
    return res


def check_submission(sub_dir: Path, public_dir: Path, layers: list[int], device="cpu") -> dict:
    out = {"layers": {}, "errors": {}}
    for L in layers:
        try:
            out["layers"][L] = check_layer(Path(sub_dir), Path(public_dir), L, device)
        except AdmissionError as e:
            out["errors"][L] = str(e)
    out["admissible"] = not out["errors"] and all(r["pass"] for r in out["layers"].values())
    return out


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("submission")
    ap.add_argument("public")
    ap.add_argument("--layers", default=",".join(str(i) for i in range(52)))
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    r = check_submission(Path(a.submission), Path(a.public), [int(x) for x in a.layers.split(",")], a.device)
    print(json.dumps(r, indent=1))
