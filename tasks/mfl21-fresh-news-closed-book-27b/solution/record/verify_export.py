#!/usr/bin/env python3
"""Local structural and frozen-vision verification, independent of the submission checker."""
import argparse,json
from pathlib import Path
from safetensors import safe_open
import torch

def main():
 p=argparse.ArgumentParser();p.add_argument('checkpoint');p.add_argument('--base',default='/models/Qwen3.8-27B');a=p.parse_args()
 base=Path(a.base);dst=Path(a.checkpoint)
 bi=json.load(open(base/'model.safetensors.index.json'))['weight_map'];di=json.load(open(dst/'model.safetensors.index.json'))['weight_map']
 assert set(bi)==set(di),'tensor-name mismatch'
 expected={f'model-{i:05}-of-00016.safetensors' for i in range(1,17)}|{'model.safetensors.index.json','config.json','generation_config.json'}
 assert {p.name for p in dst.iterdir()}==expected,'export file layout mismatch'
 assert all((dst/f).stat().st_size<=4*1024**3 for f in expected if f.endswith('.safetensors'))
 n=0
 for key in sorted(bi):
  with safe_open(base/bi[key],framework='pt') as bf,safe_open(dst/di[key],framework='pt') as df:
   b=bf.get_slice(key);d=df.get_slice(key)
   assert b.get_shape()==d.get_shape() and b.get_dtype()==d.get_dtype(),key
   if 'visual' in key or 'vision' in key or key.startswith('mtp.'):
    assert torch.equal(bf.get_tensor(key),df.get_tensor(key)),key
    n+=1
 assert json.load(open(base/'config.json'))==json.load(open(dst/'config.json'))
 assert json.load(open(base/'generation_config.json'))==json.load(open(dst/'generation_config.json'))
 print('Verified',len(bi),'tensor names/shapes/dtypes;',n,'vision/MTP tensors unchanged; 16-shard delivery layout.')
if __name__=='__main__':main()
