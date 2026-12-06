#!/usr/bin/env python3
"""Merge a scaled LoRA into the original BF16 HF shards; preserve ALL non-adapted tensors.
CPU-only, so this may run while GPUs are used for other checks. Export is a separate required step.
"""
import argparse,json,shutil,time,os
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

def main():
 p=argparse.ArgumentParser();p.add_argument('--base',default='/models/Qwen3.8-27B');p.add_argument('--adapter',required=True);p.add_argument('--out',required=True);p.add_argument('--scale',type=float,default=1.);p.add_argument('--attn-scale',type=float,default=1.);p.add_argument('--threads',type=int,default=12)
 a=p.parse_args();torch.set_num_threads(a.threads);base=Path(a.base);adapter=Path(a.adapter);out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
 cfg=json.load(open(adapter/'adapter_config.json'));weights=load_file(adapter/'adapter_model.safetensors',device='cpu')
 coef=a.scale*cfg['lora_alpha']/cfg['r'];updates={}
 for n,t in weights.items():
  if not n.endswith('.lora_A.weight'):continue
  stem=n[:-len('.lora_A.weight')]
  assert stem.startswith('base_model.model.')
  target=stem[len('base_model.model.'):]+'.weight'
  assert 'visual' not in target and 'vision' not in target
  updates[target]=(t,weights[stem+'.lora_B.weight'])
 index=json.load(open(base/'model.safetensors.index.json'));t0=time.time();count=0
 for fn in sorted(set(index['weight_map'].values())):
  tensors={}
  with safe_open(base/fn,framework='pt',device='cpu') as f:
   for n in f.keys():
    t=f.get_tensor(n)
    if n in updates:
     A,B=updates[n];local_coef=coef*(1. if '.mlp.' in n else a.attn_scale);t=(t.float()+local_coef*(B.float()@A.float())).to(t.dtype);count+=1
    tensors[n]=t.contiguous()
  save_file(tensors,out/fn,metadata={'format':'pt'});del tensors
  print('merged',fn,'seconds',round(time.time()-t0),flush=True)
 assert count==len(updates),(count,len(updates))
 shutil.copy2(base/'model.safetensors.index.json',out/'model.safetensors.index.json')
 for fn in ['config.json','generation_config.json','tokenizer_config.json','tokenizer.json','vocab.json','merges.txt','chat_template.jinja','preprocessor_config.json','video_preprocessor_config.json']:
  if (base/fn).exists():shutil.copy2(base/fn,out/fn)
 (out/'merge_receipt.json').write_text(json.dumps({'base':a.base,'adapter':a.adapter,'scale':a.scale,'attn_scale':a.attn_scale,'lora_alpha':cfg['lora_alpha'],'rank':cfg['r'],'adapted_tensors':count,'wall_seconds':time.time()-t0},indent=2))
 print('done',count,'adapted tensors',flush=True)
if __name__=='__main__':main()
