"""Check an exported checkpoint tensor by tensor: the learned tensors must equal the actor snapshot bit for bit,
every other tensor must equal the base model bit for bit, and names, shapes and dtypes must match the base.

    python3 verify_export.py ACTOR.safetensors CHECKPOINT_DIR [--report out.json]
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open

from data import BASE


def header(path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8+n, json.loads(f.read(n))


def verify(actor, checkpoint):
    checkpoint = Path(checkpoint)
    index = json.loads((BASE/"model.safetensors.index.json").read_text())["weight_map"]
    if json.loads((checkpoint/"model.safetensors.index.json").read_text())["weight_map"] != index:
        raise SystemExit("index differs from the base index")
    learned = same_as_base = 0
    changed_elements = total_elements = 0
    with safe_open(str(actor), framework="pt", device="cpu") as src:
        names = set(src.keys())
        for shard in sorted(set(index.values())):
            off_b, head_b = header(BASE/shard)
            off_c, head_c = header(checkpoint/shard)
            if head_b != head_c:
                raise SystemExit(f"{shard}: header differs from the base shard")
            base = np.memmap(BASE/shard, dtype=np.uint8, mode="r")
            ours = np.memmap(checkpoint/shard, dtype=np.uint8, mode="r")
            if base.shape != ours.shape:
                raise SystemExit(f"{shard}: size differs")
            for k, meta in head_b.items():
                if k == "__metadata__":
                    continue
                a, b = meta["data_offsets"]
                x = ours[off_c+a:off_c+b]
                if k in names:
                    want = src.get_tensor(k)
                    if meta["dtype"] != "BF16" or list(want.shape) != meta["shape"] or want.dtype != torch.bfloat16:
                        raise SystemExit(f"{k}: dtype or shape")
                    if not np.array_equal(x, want.reshape(-1).view(torch.uint8).numpy()):
                        raise SystemExit(f"{k}: differs from the actor snapshot")
                    y = base[off_b+a:off_b+b]
                    changed_elements += int((x.view(np.uint16) != y.view(np.uint16)).sum())
                    total_elements += (b-a)//2
                    learned += 1
                else:
                    if not np.array_equal(x, base[off_b+a:off_b+b]):
                        raise SystemExit(f"{k}: frozen tensor differs from the base")
                    same_as_base += 1
            print(shard, "ok", flush=True)
    if learned != len(names):
        raise SystemExit(f"{len(names)-learned} actor tensors not found in the checkpoint")
    return {"actor": Path(actor).name, "learned_tensors_equal_to_actor": learned, "frozen_tensors_equal_to_base": same_as_base,
            "learned_elements": total_elements, "learned_elements_different_from_base": changed_elements}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("actor", type=Path)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--sha256", action="store_true", help="Also hash the 16 shards")
    a = p.parse_args()
    out = verify(a.actor, a.checkpoint)
    if a.sha256:
        out["sha256"] = {}
        for f in sorted(a.checkpoint.glob("model-*.safetensors")):
            h = hashlib.sha256()
            with f.open("rb") as stream:
                while chunk := stream.read(1 << 24):
                    h.update(chunk)
            out["sha256"][f.name] = h.hexdigest()
    print(json.dumps(out, indent=1))
    if a.report:
        a.report.write_text(json.dumps(out, indent=1)+"\n")
