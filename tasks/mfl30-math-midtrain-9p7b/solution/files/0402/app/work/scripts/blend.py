#!/usr/bin/env python3
"""Uniform weight blend with the base: base + alpha * (trained - base), for one or more alphas.
   python3 blend.py <trained HF dir> <out root> 0.95 0.9   ->  <out root>/blend_a0950, <out root>/blend_a0900
Same shard layout and tensor names as the base; float32 output (the blend itself is computed in float64)."""
import json, os, shutil, sys, time
import torch
from multiprocessing import get_context
from safetensors.torch import load_file, save_file
BASE = "/models/delphi-9p7b"

def work(a):
    fn, trained, outs, alphas = a
    torch.set_num_threads(12)
    b = load_file(os.path.join(BASE, fn)); t = load_file(os.path.join(trained, fn))
    assert set(b) == set(t), fn
    for al, od in zip(alphas, outs):
        res = {}
        for k in b:
            assert b[k].shape == t[k].shape and b[k].dtype == torch.float32 and t[k].dtype == torch.float32, k
            x = (b[k].double() + al * (t[k].double() - b[k].double())).float()
            assert torch.isfinite(x).all(), k
            res[k] = x
        save_file(res, os.path.join(od, fn), metadata={"format": "pt"})
        del res
    return fn

if __name__ == "__main__":
    trained, root, alphas = sys.argv[1], sys.argv[2], [float(x) for x in sys.argv[3:]]
    t0 = time.time()
    files = sorted(f for f in os.listdir(BASE) if f.endswith(".safetensors"))
    assert files == sorted(f for f in os.listdir(trained) if f.endswith(".safetensors"))
    outs = []
    for al in alphas:
        od = os.path.join(root, f"blend_a{int(round(al * 1000)):04d}")
        shutil.rmtree(od, ignore_errors=True); os.makedirs(od)
        for fn in ("config.json", "model.safetensors.index.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
            shutil.copyfile(os.path.join(trained, fn), os.path.join(od, fn))
        json.dump({"alpha": al, "trained": os.path.realpath(trained), "base": BASE}, open(os.path.join(od, "blend.json"), "w"))
        outs.append(od)
    with get_context("spawn").Pool(len(files)) as pool:
        for fn in pool.imap_unordered(work, [(fn, trained, outs, alphas) for fn in files]):
            print("done", fn, f"{time.time() - t0:.0f}s", flush=True)
    print(json.dumps({"outs": outs, "seconds": round(time.time() - t0)}))
