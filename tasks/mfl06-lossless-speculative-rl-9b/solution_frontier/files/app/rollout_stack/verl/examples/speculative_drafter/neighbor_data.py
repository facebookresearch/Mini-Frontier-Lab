import argparse,random,time,sys
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from safetensors import safe_open
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'engine_overlays/v1/spec_decode'))
from semantic_neighbors import bits,search
def norm(x):return F.rms_norm(x.float(),(x.shape[-1],),eps=1.e-6).bfloat16()
@torch.no_grad()
def main():
    p=argparse.ArgumentParser();p.add_argument('work',type=Path);p.add_argument('--fit',action='store_true')
    p.add_argument('--rank',type=int,default=0);p.add_argument('--parts',type=int,default=1);p.add_argument('--limit',type=int,default=20000)
    p.add_argument('--dataset',type=Path);a=p.parse_args();w=a.work;dev='cuda'
    root=a.dataset or w;paths=sorted((root/'features').glob('*.safetensors'))
    basis=load_file(w/'ckpt/latent_basis.safetensors',device=dev+':0')['basis']
    def pair(ff):
        with safe_open(ff,framework='pt') as f: z=f.get_tensor('z').to(dev);loc=f.get_tensor('a').to(dev)
        with safe_open(root/'latent'/ff.name,framework='pt') as f: x=f.get_tensor('latent').to(dev).view(torch.float8_e4m3fn).bfloat16()
        return norm(F.linear(z,basis)),x,loc
    if a.fit:
        rows=[f for f in paths if int(f.stem)%53];random.Random(401).shuffle(rows)
        A=[];B=[]
        for f in rows[:128]:
            z,x,ix=pair(f);A.append(z[::2].float());B.append(x[ix[::2]+1].float())
        A=torch.cat(A).double();B=torch.cat(B).double()
        za=A.mean(0);xt=B.mean(0);A-=za;B-=xt
        # Ridge-align the native MTP residual with the target residual after
        # its known input token. Whiten only partly for angular retrieval.
        G=A.T@A/len(A);C=A.T@B/len(B)
        M=torch.linalg.solve(G+.025*G.diag().mean()*torch.eye(len(G),device=dev),C)
        lam,U=torch.linalg.eigh(B.T@B/len(B))
        W=(U*(lam+.08*lam.mean()).pow(-.24))@U.T
        torch.manual_seed(1986);rot=torch.randn((512,256),device=dev).double()/512**.5
        t=W@rot;z=M@t
        result={'sig_w':t.T.contiguous(),'sig_bias':-xt@t,'query_w':z.T.contiguous(),'query_bias':-za@z}
        save_file({k:v.bfloat16().cpu().contiguous() for k,v in result.items()},str(w/'ckpt/semantic_planes.safetensors'))
        print('fit rows',len(A),flush=True);return
    state=load_file(w/'ckpt/semantic_planes.safetensors',device=dev+':0')
    dst=root/'neighbors';dst.mkdir(exist_ok=True);tic=time.monotonic();n=0
    for ff in paths[a.rank::a.parts]:
        out=dst/ff.name
        if out.exists():continue
        z,x,loc=pair(ff)
        with safe_open(ff,framework='pt') as f:seq=f.get_tensor('seq').to(dev)
        x=bits(F.linear(x,state['sig_w'],state['sig_bias']))
        query=bits(F.linear(z,state['query_w'],state['query_bias']))
        rp=[];sc=[]
        for i in range(0,len(loc),256):
            ix=loc[i:i+256];qr=query[i:i+256];slot=torch.zeros_like(ix)
            pp,ss=search(x[None],seq[None],slot,ix,seq[ix+1],qr)
            rp.append(pp.short());sc.append(ss)
        tmp=out.with_suffix('.tmp')
        save_file({'pos':torch.cat(rp).cpu(),'score':torch.cat(sc).cpu()},str(tmp));tmp.replace(out)
        n+=1
        if n%256==0:print(n,round(time.monotonic()-tic,1),flush=True)
        if n>=a.limit:break
    print('done',n,round(time.monotonic()-tic,1),flush=True)
if __name__=='__main__':main()
