"""Full-context teacher forcing on locally generated trajectories; no generated text is retokenized."""
import argparse, ctypes, json, math, time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import Qwen3_5ForConditionalGeneration
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer

TAPS=(7,15,23)
def norm(x):
    return F.rms_norm(x.float(),(x.shape[-1],),eps=1e-6).to(torch.bfloat16)
def q8(x):
    return x.clamp(-448,448).to(torch.float8_e4m3fn).view(torch.uint8)
def mtpn(x,w):
    return (x.float()*torch.rsqrt(x.float().square().mean(-1,keepdim=True)+1e-6)*(1.+w.float())).bfloat16()

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path);p.add_argument('--output',type=Path);p.add_argument('--anchors',type=Path);p.add_argument('--parts',type=int,default=8)
    p.add_argument('rank',type=int); p.add_argument('work',type=Path)
    p.add_argument('--stride',type=int,default=6); p.add_argument('--depth',type=int,default=8)
    p.add_argument('--latent',action='store_true')
    p.add_argument('--native-adapter',action='store_true')
    p.add_argument('--also-full-taps',action='store_true')
    p.add_argument('--limit',type=int,default=100000); p.add_argument('--extra-validation',action='store_true')
    a=p.parse_args(); root=a.work
    from verl.models.transformers.fp8opus_qwen35_varlen import apply_qwen35_varlen_patch
    apply_qwen35_varlen_patch()
    lib=ctypes.CDLL(str(root/'retrieve.so'))
    intarr=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.retrieve.argtypes=[intarr,ctypes.c_int,intarr,ctypes.c_int,intarr,intarr]
    base=Path('/model-cache/base')
    model=Qwen3_5ForConditionalGeneration.from_pretrained(base,dtype=torch.bfloat16,attn_implementation='flash_attention_2',device_map={'':'cuda:0'}).eval()
    net=model.model.language_model
    taps={};extra_taps={}
    def hook(i):
        def save(module,inputs,out):
            taps[i]=norm(out[0,:,:1024].contiguous())
            if a.also_full_taps:
                extra_taps[i]=q8(norm(out[0].index_select(0,extra_index)[:,1024:]))
        return save
    for i in TAPS: net.layers[i].register_forward_hook(hook(i))
    index=json.loads((base/'model.safetensors.index.json').read_text())['weight_map']
    mtp={}
    for k,v in index.items():
        if k.startswith('mtp.'):
            with safe_open(base/v,framework='pt',device='cuda:0') as f: mtp[k]=f.get_tensor(k)
    with torch.device('meta'):
        layer=Qwen3_5DecoderLayer(model.config.text_config,layer_idx=3)
    layer.load_state_dict({k[13:]:v for k,v in mtp.items() if k.startswith('mtp.layers.0.')},assign=True);layer.eval()
    if a.native_adapter:
        with safe_open(root/'ckpt/native_basis.safetensors',framework='pt') as f:down_basis=f.get_tensor('basis').cuda()
        down_features={}
        def project(mod,inputs):
            down_features['a']=F.linear(inputs[0][0,ad_index],down_basis)
        layer.mlp.down_proj.register_forward_pre_hook(project)
    with safe_open(root/'ckpt/vocab/model.safetensors',framework='pt') as f: vocab=f.get_tensor('draft_vocab_ids').cuda()
    inv=torch.full((net.config.vocab_size,),len(vocab),device='cuda',dtype=torch.int64)
    inv[vocab]=torch.arange(len(vocab),device='cuda')
    all_files=sorted((a.data or root/'data/trajectories').glob('rep*_b*.json'))
    dst=a.output or root/'features'; dst.mkdir(exist_ok=True)
    if a.also_full_taps:
        extra_dir=dst.parent/'full_taps';extra_dir.mkdir(exist_ok=True)
    if a.latent:
        latent_dir=dst.parent/'latent';latent_dir.mkdir(exist_ok=True)
        with safe_open(root/'ckpt/latent_basis.safetensors',framework='pt') as f:basis=f.get_tensor('basis').cuda()
    n=0; nt=0; tic=time.monotonic()
    for file in all_files:
        rows=json.loads(file.read_text())['rows']
        for j,r in enumerate(rows):
            rid=int(r['rid'].split('-')[0])
            if j%a.parts!=a.rank and not(a.extra_validation and rid%53==0): continue
            path=dst/f'{rid:06}.safetensors'
            if (path.exists() and (not a.latent or (latent_dir/path.name).exists())
                    and (not a.also_full_taps or (extra_dir/path.name).exists())):continue
            seq=np.array((r['prompt_ids']+r['output_ids'])[:22528],dtype=np.int32); L=len(seq); start=len(r['prompt_ids'])-1
            anchors=np.arange(start+rid%a.stride,L-a.depth-1,a.stride,dtype=np.int32)
            if a.anchors:
                af=a.anchors/path.name
                if not af.exists():continue
                with safe_open(af,framework='np') as fi:anchors=fi.get_tensor('a').copy()
            if not len(anchors):continue
            ends=np.empty((len(anchors),8),np.int32); lens=np.empty_like(ends)
            lib.retrieve(seq,L,anchors,len(anchors),ends,lens)
            future=ends[:,:,None]+np.arange(1,a.depth+1)[None,None,:]
            ptr=np.where((future<=anchors[:,None,None]+1)&(ends[:,:,None]>=0),seq[future.clip(0,L-1)],0)
            x=torch.from_numpy(seq).to('cuda',torch.long).unsqueeze(0)
            pos=torch.arange(L,device='cuda')[None,:]
            if a.also_full_taps:extra_index=torch.from_numpy(anchors).cuda().long()
            h=net(input_ids=x,position_ids=pos,use_cache=False).last_hidden_state
            if a.also_full_taps:
                # Identical rows and slice normalization to full_features.py.
                # Here the same frozen forward also supplies the native labels.
                extra_tmp=extra_dir/(path.stem+f'.{a.rank}.tmp')
                save_file({'extra':torch.cat([extra_taps[i] for i in TAPS],1).cpu().contiguous()},str(extra_tmp))
                extra_tmp.replace(extra_dir/path.name)
            if a.latent:
                tmplat=latent_dir/(path.stem+f'.{a.rank}.tmp')
                save_file({'latent':q8(norm(F.linear(h[0],basis))).cpu().contiguous()},str(tmplat))
                tmplat.replace(latent_dir/path.name)
            if path.exists():continue
            shifted=mtpn(net.embed_tokens(x[:,1:]),mtp['mtp.pre_fc_norm_embedding.weight'])
            hn=mtpn(h[:,:-1],mtp['mtp.pre_fc_norm_hidden.weight'])
            merged=F.linear(torch.cat((shifted,hn),-1),mtp['mtp.fc.weight'])
            pos=pos[:,:-1]
            ad_index=torch.from_numpy(anchors).cuda().long() if a.native_adapter else None
            z=layer(merged,position_embeddings=net.rotary_emb(merged,pos.unsqueeze(0).expand(3,-1,-1)),attention_mask=None,position_ids=pos,use_cache=False)
            if a.native_adapter:
                raw=z[0,ad_index].float()
                inv_rms=torch.rsqrt(raw.square().mean(-1,keepdim=True)+1.e-6)
                native_labels={'native_resid':q8(raw*inv_rms),'native_proj':q8(down_features['a'].float()*inv_rms)}
            z=mtpn(z,mtp['mtp.norm.weight'])[0]
            h=h[0]; loc=torch.from_numpy(anchors).cuda().long()
            dix=loc[:,None]+1+torch.arange(a.depth,device='cuda')
            # One score per actual teacher prefix, including the mass outside the proposal vocabulary.
            top_ids=[]; top_prob=[]; sampled=[]
            for at in range(0,L-1,384):
                logits=F.linear(h[at:min(L-1,at+384)],model.lm_head.weight).float()
                lse=torch.logsumexp(logits,1,keepdim=True)
                val,ix=logits.index_select(1,vocab).topk(32,dim=1)
                top_ids.append(ix.short()); top_prob.append((val-lse).exp().half())
                actual=x[0,at+1:at+1+len(logits)].unsqueeze(1)
                sampled.append((logits.gather(1,actual)-lse).exp().flatten().float())
            local=inv[x[0]].short()
            ptr=inv[torch.from_numpy(ptr).cuda().long()]
            ptr.masked_fill_(torch.from_numpy((future>anchors[:,None,None]+1)|(ends[:,:,None]<0)).cuda(),len(vocab))
            t={
                'h':q8(norm(h[loc])), 'z':z[loc].contiguous(),
                'f':q8(torch.cat([taps[i][loc] for i in TAPS],-1)),
                'm':q8(torch.cat([taps[i][:,:128] for i in TAPS],-1)),
                'seq':local, 'a':loc.int(), 'y':local[loc[:,None]+1+torch.arange(a.depth+1,device='cuda')],
                'top':torch.cat(top_ids)[dix], 'p':torch.cat(top_prob)[dix], 'py':torch.cat(sampled)[dix],
                'ptr':ptr.short(), 'nmatch':torch.from_numpy(lens.astype(np.uint8)),
                'dist':torch.from_numpy(np.minimum(32767,anchors[:,None]+1-ends).astype(np.int16)),
                'meta':torch.tensor([L,start+1,int(len(r['output_ids'])==r.get('max_new',20480)),rid],dtype=torch.int32)
            }
            if a.native_adapter:t.update(native_labels)
            tmp=path.with_suffix(f'.{a.rank}.tmp')
            save_file({k:v.cpu().contiguous() for k,v in t.items()},str(tmp));tmp.rename(path)
            nt+=len(anchors);n+=1
            if n%32==0:print('trajectories',n,'anchors',nt,'seconds',round(time.monotonic()-tic,1),flush=True)
            if n>=a.limit:return
    print('done',n,nt,round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':main()
