#!/usr/bin/env python3
"""Write the declared checkpoint files from a trained model:

    python3 /opt/rsi/pack_checkpoint.py --in <file.pt> --out /app/submission/checkpoint [--dtype bf16|fp32|keep]

<file.pt> holds either {"config": {...}, "state_dict": {...}} (what the starter's train.py writes) or a plain state
dict. The output is exactly checkpoint/config.json (the "config" entry, or {} if there is none) and
checkpoint/weights_0.pt .. weights_3.pt: the tensors split over four files by size, each at most 4 GiB (a small
model leaves some of them nearly empty). Load them back with:

    state = {}
    for i in range(4):
        state.update(torch.load(f"{ckpt_dir}/weights_{i}.pt", map_location="cpu"))
"""
import argparse, json
from pathlib import Path

import torch

N, CAP = 4, 4 * 2 ** 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", choices=["keep", "bf16", "fp32"], default="keep",
                    help="cast floating tensors before saving (bf16 halves the size)")
    a = ap.parse_args()
    ck = torch.load(a.src, map_location="cpu", weights_only=False)
    config = ck.get("config", {}) if isinstance(ck, dict) and "state_dict" in ck else {}
    state = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
    cast = {"bf16": torch.bfloat16, "fp32": torch.float32}.get(a.dtype)
    state = {k: (v.to(cast) if cast is not None and v.is_floating_point() else v).contiguous() for k, v in state.items()}
    bins, sizes = [dict() for _ in range(N)], [0] * N
    for k, v in sorted(state.items(), key=lambda kv: -kv[1].numel() * kv[1].element_size()):
        nbytes = v.numel() * v.element_size()
        if nbytes > CAP:
            raise SystemExit(f"tensor {k} is {nbytes} bytes, more than one 4 GiB file; save it in bf16 or split it")
        i = min(range(N), key=lambda j: sizes[j])
        bins[i][k] = v
        sizes[i] += nbytes
    if max(sizes) > CAP - (64 << 20):
        raise SystemExit(f"the weights do not fit four 4 GiB files ({sizes}); save them in bf16")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(config, indent=1))
    for i in range(N):
        torch.save(bins[i], out / f"weights_{i}.pt")
    print(json.dumps({"tensors": len(state), "bytes_per_file": sizes, "config_keys": sorted(config)}))


if __name__ == "__main__":
    main()
