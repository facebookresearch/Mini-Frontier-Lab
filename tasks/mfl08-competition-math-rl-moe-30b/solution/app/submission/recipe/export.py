"""Insert learned BF16 tensors at their original locations in fresh copies of the base shards."""
import argparse
import json
import os
import shutil
import struct
import subprocess
import tempfile
from pathlib import Path

import torch
from safetensors import safe_open

from data import BASE


def read_header(f):
    n = struct.unpack("<Q", f.read(8))[0]
    return 8+n, json.loads(f.read(n))


def write_layout(snapshot, dest):
    dest.mkdir(exist_ok=True,parents=True)
    index_name = "model.safetensors.index.json"
    index = json.loads((BASE/index_name).read_text())["weight_map"]
    with safe_open(snapshot,framework="pt",device="cpu") as src:
        changed = set(src.keys())
        expected = {k for k in index if ".self_attn." in k or k.endswith("layernorm.weight") or k=="model.norm.weight"}
        if changed != expected:
            raise ValueError(f"Unexpected attention export: {len(expected-changed)} missing, {len(changed-expected)} extra")
        for shard in sorted(set(index.values())):
            temp = dest/(shard+".partial")
            subprocess.run(["cp","--reflink=auto",str(BASE/shard),str(temp)],check=True)
            with temp.open("r+b") as out:
                base_offset,header = read_header(out)
                for k in sorted(k for k in changed if index[k]==shard):
                    t = src.get_tensor(k)
                    metadata=header[k]
                    if metadata["dtype"] != "BF16" or list(t.shape)!=metadata["shape"] or str(t.dtype)!="torch.bfloat16":
                        raise ValueError(k)
                    begin,end = metadata["data_offsets"]
                    data = memoryview(t.view(-1).view(torch.uint8).numpy())
                    if data.nbytes != end-begin:
                        raise ValueError(f"Byte count for {k}")
                    out.seek(base_offset+begin)
                    out.write(data)
            if temp.stat().st_size != (BASE/shard).stat().st_size or temp.stat().st_size>4*2**30:
                raise ValueError(shard)
            os.replace(temp,dest/shard)
            print(shard,flush=True)
    for name in [index_name,"config.json","tokenizer.json","tokenizer_config.json","merges.txt","vocab.json",
                 "generation_config.json","LICENSE"]:
        shutil.copyfile(BASE/name, dest/name)
    print("Wrote full checkpoint with",len(changed),"updated tensor entries",flush=True)


def export(snapshot, dest):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".math-export-", dir=dest.parent) as scratch:
        staging = Path(scratch) / "complete"
        write_layout(snapshot, staging)
        old = Path(scratch) / "previous"
        if dest.exists():
            dest.rename(old)
        try:
            staging.rename(dest)
        except OSError:
            if old.exists():
                old.rename(dest)
            raise


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("snapshot",type=Path)
    p.add_argument("dest",type=Path)
    args=p.parse_args()
    export(args.snapshot,args.dest)
