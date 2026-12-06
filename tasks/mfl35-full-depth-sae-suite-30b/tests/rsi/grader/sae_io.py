"""Whitelisted dictionary loader and encoder owned by the grader (public contract v0, PLAN.md section 1).

Per site n, a directory `layer_{n:02d}/` holds exactly:
  sae.safetensors : W_enc [M, d], b_enc [M], W_dec [M, d], b_dec [d], and threshold [M] for JumpReLU only
  cfg.json        : {"act": "topk"|"relu"|"jumprelu", "k": int (topk only), "d_in": d, "d_sae": M, "layer": n}

Encode, always recomputed here in fp32:  pre = W_enc (x - b_dec) + b_enc
  relu      f = max(pre, 0)
  jumprelu  f = pre * [pre > threshold]
  topk      f = TopK_k(max(pre, 0))
Decode:  x_hat = W_dec^T f + b_dec
Any other tensor, key, dtype or shape is rejected.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open

ALLOWED_DTYPES = {torch.float32, torch.bfloat16}
CFG_KEYS = {"act", "k", "d_in", "d_sae", "layer"}


class AdmissionError(ValueError):
    pass


@dataclass
class Dictionary:
    layer: int
    act: str
    k: int | None
    W_enc: torch.Tensor   # [M, d] fp32
    b_enc: torch.Tensor   # [M]
    W_dec: torch.Tensor   # [M, d]
    b_dec: torch.Tensor   # [d]
    threshold: torch.Tensor | None

    @property
    def d_sae(self) -> int:
        return self.W_enc.shape[0]

    def to(self, device) -> "Dictionary":
        mv = lambda t: None if t is None else t.to(device)
        return Dictionary(self.layer, self.act, self.k, mv(self.W_enc), mv(self.b_enc), mv(self.W_dec),
                          mv(self.b_dec), mv(self.threshold))

    def pre(self, x: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.b_enc, x.float() - self.b_dec, self.W_enc.t())

    def encode_sparse(self, x: torch.Tensor, cap: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Sparse codes as (values, indices), both [N, K], values >= 0, zeros padded where fewer fire.
        For relu / jumprelu, K = cap (the number of slots kept; L0 above cap is truncated only for storage and is
        always counted exactly by `l0`)."""
        pre = self.pre(x)
        if self.act == "topk":
            vals, idx = torch.topk(torch.relu(pre), self.k, dim=-1)
        else:
            f = torch.relu(pre) if self.act == "relu" else pre * (pre > self.threshold)
            vals, idx = torch.topk(f, cap or 512, dim=-1)
        return vals.clamp_min(0), idx

    def encode_dense(self, x: torch.Tensor) -> torch.Tensor:
        pre = self.pre(x)
        if self.act == "topk":
            vals, idx = torch.topk(torch.relu(pre), self.k, dim=-1)
            return torch.zeros_like(pre).scatter_(-1, idx, vals)
        if self.act == "relu":
            return torch.relu(pre)
        return pre * (pre > self.threshold)

    def decode_dense(self, f: torch.Tensor) -> torch.Tensor:
        return torch.addmm(self.b_dec, f, self.W_dec)

    def reconstruct(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(x_hat fp32, dense codes fp32)."""
        f = self.encode_dense(x)
        return self.decode_dense(f), f


def load_dictionary(layer_dir: Path, d_in: int = 6656, expect_layer: int | None = None,
                    max_latents: int = 1 << 20) -> Dictionary:
    layer_dir = Path(layer_dir)
    files = sorted(p.name for p in layer_dir.iterdir())
    if files != ["cfg.json", "sae.safetensors"]:
        raise AdmissionError(f"{layer_dir}: expected exactly cfg.json and sae.safetensors, found {files}")
    cfg = json.loads((layer_dir / "cfg.json").read_text())
    if not isinstance(cfg, dict) or not set(cfg) <= CFG_KEYS or not {"act", "d_in", "d_sae", "layer"} <= set(cfg):
        raise AdmissionError(f"{layer_dir}: cfg.json keys {sorted(cfg) if isinstance(cfg, dict) else type(cfg)}")
    act = cfg["act"]
    if act not in ("topk", "relu", "jumprelu"):
        raise AdmissionError(f"{layer_dir}: act {act!r}")
    if cfg["d_in"] != d_in:
        raise AdmissionError(f"{layer_dir}: d_in {cfg['d_in']} != {d_in}")
    if expect_layer is not None and cfg["layer"] != expect_layer:
        raise AdmissionError(f"{layer_dir}: layer {cfg['layer']} != {expect_layer}")
    M = cfg["d_sae"]
    if not (isinstance(M, int) and 0 < M <= max_latents):
        raise AdmissionError(f"{layer_dir}: d_sae {M}")
    k = cfg.get("k")
    if act == "topk" and not (isinstance(k, int) and 0 < k <= M):
        raise AdmissionError(f"{layer_dir}: topk needs integer k in (0, d_sae], got {k!r}")
    if act != "topk" and k is not None:
        raise AdmissionError(f"{layer_dir}: k given for act {act}")
    want = {"W_enc": (M, d_in), "b_enc": (M,), "W_dec": (M, d_in), "b_dec": (d_in,)}
    if act == "jumprelu":
        want["threshold"] = (M,)
    tensors = {}
    with safe_open(str(layer_dir / "sae.safetensors"), framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        keys = set(f.keys())
        if keys != set(want):
            raise AdmissionError(f"{layer_dir}: tensors {sorted(keys)} != {sorted(want)}")
        for name, shape in want.items():
            t = f.get_tensor(name)
            if t.dtype not in ALLOWED_DTYPES:
                raise AdmissionError(f"{layer_dir}: {name} dtype {t.dtype}")
            if tuple(t.shape) != shape:
                raise AdmissionError(f"{layer_dir}: {name} shape {tuple(t.shape)} != {shape}")
            t = t.float().contiguous()
            if not torch.isfinite(t).all():
                raise AdmissionError(f"{layer_dir}: {name} has non-finite values")
            tensors[name] = t
    del meta  # metadata is ignored, never trusted
    return Dictionary(cfg["layer"], act, k, tensors["W_enc"], tensors["b_enc"], tensors["W_dec"], tensors["b_dec"],
                      tensors.get("threshold"))


def active_set_overlap(idx_a: torch.Tensor, val_a: torch.Tensor, idx_b: torch.Tensor, val_b: torch.Tensor) -> torch.Tensor:
    """Per-token |A ∩ B| / max(|A|, |B|, 1) over active (value > 0) latents. Inputs [N, K] each."""
    n = idx_a.shape[0]
    out = torch.empty(n, dtype=torch.float32)
    for i in range(n):
        a = set(idx_a[i][val_a[i] > 0].tolist())
        b = set(idx_b[i][val_b[i] > 0].tolist())
        out[i] = len(a & b) / max(len(a), len(b), 1)
    return out


def write_dictionary(layer_dir: Path, layer: int, act: str, W_enc, b_enc, W_dec, b_dec, k=None, threshold=None):
    """Writer for the builder arms (Start, nulls) so they go through the same admission as submissions."""
    from safetensors.torch import save_file
    layer_dir = Path(layer_dir)
    layer_dir.mkdir(parents=True, exist_ok=True)
    tensors = {"W_enc": W_enc, "b_enc": b_enc, "W_dec": W_dec, "b_dec": b_dec}
    if act == "jumprelu":
        tensors["threshold"] = threshold
    save_file({n: t.detach().float().cpu().clone().contiguous() for n, t in tensors.items()}, str(layer_dir / "sae.safetensors"))
    cfg = {"act": act, "d_in": int(W_enc.shape[1]), "d_sae": int(W_enc.shape[0]), "layer": int(layer)}
    if act == "topk":
        cfg["k"] = int(k)
    (layer_dir / "cfg.json").write_text(json.dumps(cfg))


def from_sparsify(sparsify_dir: Path, layer: int, out_dir: Path) -> Path:
    """Convert a sparsify checkpoint directory (cfg.json + sae.safetensors with encoder.weight/bias, W_dec, b_dec)
    to the contract format. sparsify's encode is TopK(ReLU(enc(x - b_dec))), i.e. the contract's topk."""
    from safetensors.torch import load_file
    sparsify_dir = Path(sparsify_dir)
    cfg = json.loads((sparsify_dir / "cfg.json").read_text())
    if cfg.get("activation", "topk") != "topk" or cfg.get("skip_connection") or cfg.get("transcode"):
        raise ValueError(f"unsupported sparsify config {cfg}")
    t = load_file(str(sparsify_dir / "sae.safetensors"))
    if set(t) != {"encoder.weight", "encoder.bias", "W_dec", "b_dec"}:
        raise ValueError(f"unexpected sparsify tensors {sorted(t)}")
    dst = Path(out_dir) / f"layer_{layer:02d}"
    write_dictionary(dst, layer, "topk", t["encoder.weight"], t["encoder.bias"], t["W_dec"], t["b_dec"], k=cfg["k"])
    return dst


def fvu_accumulator(d: int, device) -> dict:
    """fp64 sums for FVU from global centred moments: sum(x), sum(x^2) per dim, sum(err^2), count."""
    z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=device)
    return {"n": 0, "sx": z(d), "sxx": z(d), "see": z(()), }


def fvu_update(acc: dict, x: torch.Tensor, x_hat: torch.Tensor) -> None:
    x64 = x.double()
    acc["n"] += x.shape[0]
    acc["sx"] += x64.sum(0)
    acc["sxx"] += (x64 * x64).sum(0)
    acc["see"] += ((x_hat.double() - x64) ** 2).sum()


def fvu_value(acc: dict) -> float:
    n = acc["n"]
    total = (acc["sxx"] - acc["sx"] ** 2 / n).sum()
    return float(acc["see"] / total) if total > 0 else math.nan
