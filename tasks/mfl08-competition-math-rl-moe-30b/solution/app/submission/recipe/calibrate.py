"""Scale the final RMSNorm weight of an actor snapshot: calibrate.py INPUT OUTPUT SCALE

The output head is linear without bias, so multiplying `model.norm.weight` by SCALE multiplies every logit by
SCALE. A server that samples at temperature T then produces what the unscaled actor produces at temperature
T/SCALE; greedy decoding is unchanged. The product is formed in FP32 and rounded once to BF16."""
import argparse
import os
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

FINAL_NORM = "model.norm.weight"


def calibrate(source, output, scale):
    tensors = {}
    with safe_open(source, framework="pt", device="cpu") as f:
        if FINAL_NORM not in f.keys():
            raise ValueError(f"{source} has no {FINAL_NORM}")
        for key in f.keys():
            tensors[key] = f.get_tensor(key)
    tensors[FINAL_NORM] = (tensors[FINAL_NORM].float() * float(scale)).to(torch.bfloat16).contiguous()
    fd, name = tempfile.mkstemp(prefix=output.name + ".", suffix=".part", dir=output.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        save_file(tensors, str(tmp))
        tmp.replace(output)
    finally:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("input", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("scale", type=float)
    a = p.parse_args()
    calibrate(a.input, a.output, a.scale)
