"""Build a disposable sampler cache from the pinned base. Only frozen experts use block FP8."""
import argparse
import json
import os
import shutil
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from data import BASE


def quantize(v):
    rows, cols = v.shape
    assert v.dtype == torch.bfloat16 and rows % 128 == cols % 128 == 0
    blocks = v.reshape(rows//128,128,cols//128,128).float()
    scale = (blocks.abs().amax((1,3)).clamp_min_(1.e-12)/448.).contiguous()
    packed = (blocks/scale[:,None,:,None]).clamp_(-448.,448.).to(torch.float8_e4m3fn).reshape(rows,cols)
    return packed, scale


def main(dest):
    if (dest/"ready").exists():
        return
    dest.mkdir(exist_ok=True,parents=True)
    index = json.loads((BASE/"model.safetensors.index.json").read_text())["weight_map"]
    out_index, total = {}, 0
    for shard in sorted(set(index.values())):
        with safe_open(BASE/shard, framework="pt", device="cpu") as f:
            tensors = {}
            for k in f.keys():
                v = f.get_tensor(k)
                if ".mlp.experts." in k:
                    tensors[k], tensors[k[:-6]+"weight_scale_inv"] = quantize(v)
                else:
                    tensors[k] = v
            save_file(tensors,str(dest/(shard+".part")),metadata={"format":"pt"})
            os.replace(dest/(shard+".part"),dest/shard)
            out_index.update({k:shard for k in tensors})
            total += sum(v.numel()*v.element_size() for v in tensors.values())
        print("Converted",shard,flush=True)
    cfg = json.loads((BASE/"config.json").read_text())
    ignored = sorted({k.removesuffix(".weight") for k in index if ".mlp.experts." not in k} |
                     {f"model.layers.{i}.self_attn.qkv_proj" for i in range(48)})
    cfg["quantization_config"] = {"quant_method":"fp8","weight_block_size":[128,128],
                                   "activation_scheme":"dynamic","ignored_layers":ignored}
    (dest/"model.safetensors.index.json").write_text(json.dumps({"metadata":{"total_size":total},"weight_map":out_index}))
    (dest/"config.json").write_text(json.dumps(cfg,indent=1))
    for fn in ("generation_config.json","merges.txt","vocab.json","tokenizer_config.json","tokenizer.json","LICENSE"):
        shutil.copyfile(BASE/fn,dest/fn)
    (dest/"ready").touch()


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    main(a.destination)
