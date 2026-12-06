"""Untrained ("step-0") TopK dictionary null at chosen layers, with sparsify's initialisation (W_enc ~ U(-1/sqrt(d),
1/sqrt(d)), zero encoder bias, W_dec = unit-norm rows of W_enc) and b_dec taken from a reference dictionary at the same
layer (sparsify sets b_dec to the data mean; a trained b_dec approximates it). Deterministic per layer.

    python -m grader.init_null --ref ARM_DIR --layers 3,9,15 --out DIR [--latents 53248 --k 64]
"""
import argparse
from pathlib import Path

import torch

from .sae_io import load_dictionary, write_dictionary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--layers", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--latents", type=int, default=53248)
    ap.add_argument("--k", type=int, default=64)
    a = ap.parse_args()
    for L in (int(x) for x in a.layers.split(",")):
        ref = load_dictionary(Path(a.ref) / f"layer_{L:02d}", expect_layer=L)
        d = ref.W_enc.shape[1]
        g = torch.Generator().manual_seed(1000 + L)
        W = (torch.rand(a.latents, d, generator=g) * 2 - 1) / d ** 0.5
        write_dictionary(Path(a.out) / f"layer_{L:02d}", L, "topk", W, torch.zeros(a.latents),
                         W / W.norm(dim=1, keepdim=True), ref.b_dec, k=a.k)
        print(f"init null layer {L}")
