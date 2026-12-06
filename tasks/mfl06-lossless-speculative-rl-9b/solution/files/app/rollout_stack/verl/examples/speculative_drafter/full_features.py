"""Extra target residual coordinates at proposal anchors only. Read training
prefixes with the same BF16 teacher as features.py, stopping at the last tap."""
import argparse,json,time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3_5ForConditionalGeneration
from features import TAPS,norm,q8,mtpn
class EndOfTaps(Exception):pass
@torch.inference_mode()
def main():
    p=argparse.ArgumentParser();p.add_argument('rank',type=int);p.add_argument('work',type=Path);p.add_argument('--parts',type=int,default=8);p.add_argument('--dataset',type=Path);p.add_argument('--native',action='store_true');a=p.parse_args()
    from verl.models.transformers.fp8opus_qwen35_varlen import apply_qwen35_varlen_patch
    apply_qwen35_varlen_patch()
    model=Qwen3_5ForConditionalGeneration.from_pretrained('/model-cache/base',dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':'cuda:0'}).eval()
    net=model.model.language_model;taps={}
    if a.native:
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer
        base=Path('/model-cache/base')
        weight_map=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
        mtp={}
        for k,v in weight_map.items():
            if k.startswith('mtp.'):
                with safe_open(base/v,framework='pt',device='cuda:0') as f:mtp[k]=f.get_tensor(k)
        with torch.device('meta'):layer=Qwen3_5DecoderLayer(model.config.text_config,layer_idx=3)
        layer.load_state_dict({k[13:]:v for k,v in mtp.items() if k.startswith('mtp.layers.0.')},assign=True);layer.eval()
        with safe_open(a.work/'ckpt/native_basis.safetensors',framework='pt') as f:down_basis=f.get_tensor('basis').cuda()
        def down_hook(mod,args):taps['projected']=F.linear(args[0][0,index],down_basis)
        layer.mlp.down_proj.register_forward_pre_hook(down_hook)
    def hook(layer):
        def save(mod,inputs,out):
            taps[layer]=q8(norm(out[0].index_select(0,index)[:,1024:]))
            if layer==TAPS[-1] and not a.native:raise EndOfTaps()
        return save
    for i in TAPS:net.layers[i].register_forward_hook(hook(i))
    root=a.dataset or a.work;dst=root/'full_taps';dst.mkdir(exist_ok=True);n=0;tic=time.monotonic()
    for f in sorted((root/'data/trajectories').glob('rep*_b*.json')):
        for j,r in enumerate(json.loads(f.read_text())['rows']):
            if j%a.parts!=a.rank:continue
            name=f"{int(r['rid'].split('-')[0]):06}.safetensors";d=dst/name
            if d.exists():continue
            if not (root/'features'/name).exists():continue
            with safe_open(root/'features'/name,framework='pt') as sf:index=sf.get_tensor('a').long().cuda()
            x=torch.tensor((r['prompt_ids']+r['output_ids'])[:22528],device='cuda')[None]
            taps.clear()
            pos=torch.arange(x.shape[1],device=x.device)[None]
            try:h=net(input_ids=x,position_ids=pos,use_cache=False).last_hidden_state
            except EndOfTaps:pass
            assert len(taps)==3
            data={'extra':torch.cat([taps[i] for i in TAPS],1)}
            if a.native:
                shifted=mtpn(net.embed_tokens(x[:,1:]),mtp['mtp.pre_fc_norm_embedding.weight'])
                hn=mtpn(h[:,:-1],mtp['mtp.pre_fc_norm_hidden.weight'])
                merged=F.linear(torch.cat((shifted,hn),-1),mtp['mtp.fc.weight'])
                pos=pos[:,:-1]
                zz=layer(merged,position_embeddings=net.rotary_emb(merged,pos.unsqueeze(0).expand(3,-1,-1)),attention_mask=None,position_ids=pos,use_cache=False)
                raw=zz[0,index].float();si=torch.rsqrt(raw.square().mean(-1,keepdim=True)+1.e-6)
                data.update(native_resid=q8(raw*si),native_proj=q8(taps['projected'].float()*si))
            tmp=d.with_suffix('.tmp');save_file({k:v.cpu().contiguous() for k,v in data.items()},str(tmp));tmp.replace(d)
            n+=1
            if n%128==0:print(n,round(time.monotonic()-tic,1),flush=True)
    print('done',a.rank,n,round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':main()
