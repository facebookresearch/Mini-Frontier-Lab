"""Independent full-vocabulary teacher forcing of two generated sample arms."""
import argparse,json,math
from pathlib import Path
import torch
from torch.nn import functional as F
import numpy as np
def main():
    ap=argparse.ArgumentParser();ap.add_argument('out',type=Path);ap.add_argument('rank',type=int);ap.add_argument('mode')
    a=ap.parse_args()
    from transformers import Qwen3_5ForConditionalGeneration
    from verl.models.transformers.fp8opus_qwen35_varlen import apply_qwen35_varlen_patch
    apply_qwen35_varlen_patch()
    model=Qwen3_5ForConditionalGeneration.from_pretrained('/model-cache/base',dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':'cuda:0'}).eval()
    net=model.model.language_model;dest=a.out/f'{a.mode}_{a.rank}.stats.json';items=[];torch.manual_seed(827+a.rank+413*(a.mode=='on'))
    for r in json.loads((a.out/f'{a.mode}_{a.rank}.json').read_text()):
        x=torch.tensor(r['prompt']+r['ids'],device='cuda')[None];n=len(r['prompt']);lp=torch.tensor(r['lp'],device='cuda')
        with torch.inference_mode():
            h=net(input_ids=x,position_ids=torch.arange(x.shape[1],device='cuda')[None],use_cache=False).last_hidden_state[0,n-1:-1]
            seq=x[0,n:];values=[];pits=[]
            for i in range(0,len(seq),128):
                logits=F.linear(h[i:i+128],model.lm_head.weight).float();y=seq[i:i+128,None];row=logits.gather(1,y)
                p=logits.softmax(-1);logz=logits.logsumexp(-1)
                greater=(p*(logits>row)).sum(1);equal=(p*(logits==row)).sum(1)
                pit=(greater+torch.rand(len(greater),device='cuda')*equal).clamp(0,1);pits.append(pit)
                lpy=row[:,0]-logz
                arg=(logits.argmax(1)==y[:,0]).float()-p.amax(1)
                centered=row[:,0]-(p*logits).sum(1)
                replay=lp[i:i+len(y)]-lpy
                values.append(torch.stack([arg,centered,replay,replay.abs(),lpy],1))
            v=torch.cat(values);pits=torch.cat(pits)
            row=dict(tag=r['tag'],rep=r['rep'],n=len(v),sums=v.double().sum(0).tolist(),
                    pit=v.new_tensor(torch.histc(pits,bins=100,min=0.,max=1.)).int().tolist())
            items.append(row)
    dest.write_text(json.dumps(items))
    print('SCORED',a.mode,a.rank,sum(r['n'] for r in items),flush=True)
if __name__=='__main__':main()
