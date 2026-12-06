"""Check the private GPTQ bit layout, BF16 scales, and actual Marlin projection."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open
from vllm.v1.spec_decode.proposal_linear import GroupLinear

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('model',type=Path)
    args=p.parse_args();torch.manual_seed(521);torch.set_num_threads(2)
    with safe_open(args.model/'model.safetensors',framework='pt') as sf:
        cfg=json.loads((args.model/'config.json').read_text())['text_config']
        expected={'head0','head1','head2','native'}
        if cfg.get('mtp_packed_gates'):expected.update({'anchor','shared','gate0','gate1','gate2'})
        names=sorted(k for k in sf.keys() if k.endswith('.codes'))
        assert cfg.get('mtp_packed_readout') and set(names)=={'student.packed.'+k+'.codes' for k in expected}
        for name in names:
            codes=sf.get_tensor(name).cuda()
            sk=name.removesuffix('.codes')+'.scales'
            if sk in sf.keys():scales=sf.get_tensor(sk).cuda()
            else:
                from vllm.v1.spec_decode.private_weights import SUFFIX,decode
                scales=decode(sf.get_tensor(sk+SUFFIX)).cuda()
            packed=GroupLinear.from_checkpoint(SimpleNamespace(codes=codes,scales=scales))
            k,n=codes.shape[0]*8,codes.shape[1]
            # Probe all nibble positions and many independent 64-channel
            # groups with basis vectors; these products are exactly representable.
            c=torch.randperm(k,device='cuda')[:48]
            x=torch.zeros((len(c),k),device='cuda',dtype=torch.bfloat16)
            x[torch.arange(len(c),device='cuda'),c]=1
            nibble=(codes[c//8]>>(4*(c%8))[:,None])&15
            expected=((nibble.float()-8.)*scales[c//64].float()).bfloat16()
            torch.testing.assert_close(packed(x),expected,atol=0,rtol=0)
            # For sums of many products, Marlin and cuBLAS need not have the
            # same BF16 reduction order. Compare a random dense multiplication.
            ar=torch.arange(8,device='cuda')
            unp=(((codes[:,:,None]>>(4*ar))&15).permute(1,0,2).reshape(n,k).float()-8).reshape(n,k//64,64)
            w=(unp*scales.T.float()[:,:,None]).reshape(n,k).bfloat16().contiguous()
            x=torch.randn((17,k),device='cuda',dtype=torch.bfloat16)
            ref=torch.nn.functional.linear(x,w).float();out=packed(x).float()
            rms=(out-ref).square().mean().sqrt()/ref.square().mean().sqrt()
            if not float(rms)<.007:raise ValueError((name,float(rms)))
            print(name,'48 basis vectors exact, relative RMS:',float(rms),flush=True)
if __name__=='__main__':main()
