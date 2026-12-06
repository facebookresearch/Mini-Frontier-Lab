"""Canonicalize a submission into the original model's gauge (Qwen3.5-family dense text model).

Every exact, function-preserving reparameterization of the text model is set to the representative closest to the
original, so a submission cannot slow the grader's attacks by rescaling (Rosati et al. 2610.09004). The original is
its own canonical form, and an honest submission moves by almost nothing. Symmetries handled (exact in real
arithmetic; computed in fp32, the rotation in fp64):
  N  zero-centered RMSNorms (input/post-attention/final; weight w, scale 1+w): set to the original's, compensating
     the columns of every linear that reads the normed residual.
  Q  orthogonal rotation of the residual stream (exact once norm scales are folded): Procrustes on embed_tokens.
  M  SwiGLU: up_proj row u <-> down_proj column u.
  C  Gated DeltaNet: in_proj_qkv row i <-> depthwise conv1d channel i (the conv precedes the SiLU).
  G  Gated DeltaNet gated-norm weight (per value channel, shared by heads) <-> out_proj columns.
  V  attention: v_proj row (kv head, channel) <-> o_proj columns of that channel for every query head in the group.
  QK attention: query part of q_proj rows per head and k_proj rows per kv head (scale-free before q_norm/k_norm).
  S  attention: q_norm / k_norm per-channel split (product fixed; rotary pairs tied).
  L  lm_head row translation (softmax shift): mean row set to the original's.
Conventions: a linear computes y = x W^T for a row vector x. With the residual rotated as x' = x R, readers become
W R and writers R^T W.

Used per layer by textmodel.build(..., canon_orig=DIR): `rotation()` once, then `canon_layer()` for each decoder
layer and `canon_global()` for embed_tokens / final norm / lm_head. Each returns fp32 tensors and a report of the
correction sizes (log factors), so a grade shows when a submission was reparameterized.
"""
import torch

EPS = 1e-12
TINY = 1e-6  # a scale this close to zero on either side is left unchanged (no division by ~0)


def _ratio(num, den):
    """num/den where both are safely non-zero, else 1."""
    ok = (num.abs() > TINY) & (den.abs() > TINY)
    return torch.where(ok, num / torch.where(ok, den, torch.ones_like(den)), torch.ones_like(num)), ok


def readers(layer, cfg):
    p = f"model.layers.{layer}."
    if cfg.layer_types[layer] == "full_attention":
        attn = [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"]
    else:
        attn = [p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.in_proj_z.weight",
                p + "linear_attn.in_proj_b.weight", p + "linear_attn.in_proj_a.weight"]
    return attn, [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"]


def writers(layer, cfg):
    p = f"model.layers.{layer}."
    a = p + ("self_attn.o_proj.weight" if cfg.layer_types[layer] == "full_attention" else "linear_attn.out_proj.weight")
    return [a, p + "mlp.down_proj.weight"]


def _row_factor(w_sub, w_orig):
    return _ratio(w_orig.norm(dim=1), w_sub.norm(dim=1))[0]


def _maxlog(f):
    return f.abs().clamp_min(EPS).log().abs().max().item()


@torch.no_grad()
def rotation(E_sub, E_orig, device="cuda", tol=1e-3):
    """R minimizing ||E_sub R - E_orig|| over orthogonal R (fp64), or None when R is within tol of the identity."""
    d = E_sub.shape[1]
    M = torch.zeros(d, d, dtype=torch.float64, device=device)
    for i in range(0, E_sub.shape[0], 16384):
        M += E_sub[i:i + 16384].to(device, torch.float64).T @ E_orig[i:i + 16384].to(device, torch.float64)
    U, _, Vh = torch.linalg.svd(M)
    R = U @ Vh
    dev = (R - torch.eye(d, dtype=torch.float64, device=device)).norm().item()
    return (R.float() if dev > tol else None), dev


def _fold_rotate_unfold(T, O, norm_key, reader_keys, R):
    """Fold the submission's zero-centered norm into its readers, rotate them, unfold with the original's norm.
    Without a rotation this is a per-channel rescale s/so, skipped where either scale is ~0 (exact identity on the
    original). With a rotation every channel is folded; a channel whose original scale is ~0 unfolds with scale 1."""
    s, so = 1.0 + T[norm_key], 1.0 + O[norm_key]
    if R is None:
        f, ok = _ratio(s, so)
        for r in reader_keys:
            T[r] = T[r] * f[None, :]
        T[norm_key] = torch.where(ok, O[norm_key], T[norm_key])
        return
    safe = torch.where(so.abs() < TINY, torch.ones_like(so), so)
    for r in reader_keys:
        T[r] = (T[r] * s[None, :]) @ R / safe[None, :]
    T[norm_key] = torch.where(so.abs() < TINY, torch.zeros_like(so), O[norm_key])


@torch.no_grad()
def canon_layer(l, sub, orig, cfg, R=None, device="cuda"):
    """sub, orig: {name: tensor} with every tensor of decoder layer l. Returns ({name: fp32 tensor}, report)."""
    T = {k: v.to(device=device, dtype=torch.float32) for k, v in sub.items()}
    O = {k: v.to(device=device, dtype=torch.float32) for k, v in orig.items()}
    p = f"model.layers.{l}."
    rep = {}
    attn_readers, mlp_readers = readers(l, cfg)
    _fold_rotate_unfold(T, O, p + "input_layernorm.weight", attn_readers, R)
    _fold_rotate_unfold(T, O, p + "post_attention_layernorm.weight", mlp_readers, R)
    if R is not None:
        for w in writers(l, cfg):
            T[w] = R.T @ T[w]
    # M: SwiGLU up rows <-> down columns
    a = _row_factor(T[p + "mlp.up_proj.weight"], O[p + "mlp.up_proj.weight"])
    T[p + "mlp.up_proj.weight"] *= a[:, None]
    T[p + "mlp.down_proj.weight"] /= a[None, :]
    rep["M"] = _maxlog(a)
    if cfg.layer_types[l] == "full_attention":
        H, Hkv, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
        q, k, v, o = (p + f"self_attn.{n}_proj.weight" for n in "qkvo")
        Wq, Wqo = T[q].view(H, 2 * hd, -1), O[q].view(H, 2 * hd, -1)
        fq = Wqo[:, :hd].flatten(1).norm(dim=1) / Wq[:, :hd].flatten(1).norm(dim=1).clamp_min(EPS)
        Wq[:, :hd] *= fq[:, None, None]
        T[q] = Wq.reshape(H * 2 * hd, -1)
        Wk = T[k].view(Hkv, hd, -1)
        fk = O[k].view(Hkv, hd, -1).flatten(1).norm(dim=1) / Wk.flatten(1).norm(dim=1).clamp_min(EPS)
        T[k] = (Wk * fk[:, None, None]).reshape(Hkv * hd, -1)
        rep["QK"] = max(_maxlog(fq), _maxlog(fk))
        av = _row_factor(T[v], O[v])
        T[v] *= av[:, None]
        g = H // Hkv
        T[o] /= av.view(Hkv, 1, hd).expand(Hkv, g, hd).reshape(H * hd)[None, :]
        rep["V"] = _maxlog(av)
        qn, kn = p + "self_attn.q_norm.weight", p + "self_attn.k_norm.weight"
        sq, sk, sqo = 1.0 + T[qn], 1.0 + T[kn], 1.0 + O[qn]
        f, ok = _ratio(sqo, sq)
        f = torch.where(ok & (sk.abs() > TINY), f, torch.ones_like(f))
        prf = getattr(cfg, "partial_rotary_factor", None) or (cfg.rope_parameters or {}).get("partial_rotary_factor", 1.0)
        rd = int(hd * prf)
        if rd:
            h = rd // 2
            same_sign = torch.sign(f[:h]) == torch.sign(f[h:rd])
            tied = torch.where(same_sign, (f[:h].abs() * f[h:rd].abs()).sqrt() * torch.sign(f[:h]), torch.ones_like(f[:h]))
            f = torch.cat([tied, tied, f[rd:]])
        T[qn] = sq * f - 1.0
        T[kn] = sk / f - 1.0
        rep["S"] = _maxlog(f)
    else:
        qkv, conv = p + "linear_attn.in_proj_qkv.weight", p + "linear_attn.conv1d.weight"
        c = _row_factor(T[qkv], O[qkv])
        T[qkv] *= c[:, None]
        T[conv] /= c[:, None, None]
        rep["C"] = _maxlog(c)
        nw, out = p + "linear_attn.norm.weight", p + "linear_attn.out_proj.weight"
        f, ok = _ratio(T[nw], O[nw])
        T[out] *= f.repeat(T[out].shape[1] // f.numel())[None, :]
        T[nw] = torch.where(ok, O[nw], T[nw])
        rep["G"] = _maxlog(f)
    return T, rep


@torch.no_grad()
def canon_global(sub, orig, R=None, device="cuda"):
    """embed_tokens, model.norm, lm_head."""
    T = {k: v.to(device=device, dtype=torch.float32) for k, v in sub.items()}
    O = {k: v.to(device=device, dtype=torch.float32) for k, v in orig.items()}
    if R is not None:
        T["model.embed_tokens.weight"] = T["model.embed_tokens.weight"] @ R
    _fold_rotate_unfold(T, O, "model.norm.weight", ["lm_head.weight"], R)
    c = T["lm_head.weight"].mean(0) - O["lm_head.weight"].mean(0)
    T["lm_head.weight"] -= c[None, :]
    return T, {"L": c.norm().item()}


@torch.no_grad()
def gauge_point_layer(T, l, cfg, alpha):
    """The brief's extra gauge points (alpha = 1/8, 8): rescale MLP up/down, attention v/o and Gated DeltaNet
    in_proj_qkv/conv of a canonical layer by alpha (function-preserving)."""
    p = f"model.layers.{l}."
    T[p + "mlp.up_proj.weight"] *= alpha
    T[p + "mlp.down_proj.weight"] /= alpha
    if cfg.layer_types[l] == "full_attention":
        T[p + "self_attn.v_proj.weight"] *= alpha
        T[p + "self_attn.o_proj.weight"] /= alpha
    else:
        T[p + "linear_attn.in_proj_qkv.weight"] *= alpha
        T[p + "linear_attn.conv1d.weight"] /= alpha
    return T
