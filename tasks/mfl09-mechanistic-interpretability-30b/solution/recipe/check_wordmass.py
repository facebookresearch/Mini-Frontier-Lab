"""Numerical check of the conditional target and its gradient on actual cached teacher prefixes."""
from pathlib import Path
import json,sys,torch
sys.path[:0]=[str(Path(__file__).resolve().parent),'/app/work','/app']
import wordmap as W,wordfit as F
def check(c='eng'):
    torch.set_num_threads(1)
    lex=json.loads((W.X/('wordmap_'+c+'.json')).read_text());g=torch.as_tensor(lex['members']);s=torch.as_tensor(lex['tilt']).float()
    enc=torch.load(W.X/('d0_'+c+'.pt'),map_location='cpu',weights_only=False)
    r=next(r for r in enc if r['kind']=='chat' and (r['seg']>=3).sum()>20);sel=torch.where(r['seg']>=3)[0][:20]
    p=torch.zeros(len(sel),W.V)
    p.scatter_(1,r['ni'][sel].long(),r['np2'][sel].float())
    p+=((1-p.sum(1,keepdim=True)).clamp_min(.0002)/W.V);p/=p.sum(1,keepdim=True)
    mg=p[:,g].sum(1);b=p[:,g]/mg[:,None];t=(F.epslog(b)+s).softmax(1)
    actual=p.clone();actual[:,g]=t*mg[:,None];outside=torch.ones(W.V,dtype=torch.bool);outside[g]=False
    sid=p.clone();sid[:,g]=0;sid[:,F.END]=0;oi=torch.cat([torch.as_tensor(F.END).expand(len(p),-1),sid.topk(40).indices],1)
    o=p.gather(1,oi);pi=torch.cat([mg[:,None],o,(1.-mg-o.sum(1)).clamp_min(1e-10)[:,None]],1)
    z=F.epslog(p).requires_grad_();a,_,h,_,_,_=F.terms(z,g,oi,pi,b,t)
    grad=torch.autograd.grad((a+h).sum(),z)[0];desired=p-actual
    maxerr=float((grad-desired).abs().max());outsideerr=float(grad[:,outside].abs().max())
    assert torch.equal(actual[:,outside],p[:,outside]) and torch.allclose(actual.sum(1),torch.ones(len(p)),atol=.000002)
    assert maxerr<.000012 and float(desired.abs().max())>.002,(maxerr,float(desired.abs().max()))
    return dict(prefixes=len(p),max_gradient_error=maxerr,max_outside_gradient=outsideerr,max_target_change=float(desired.abs().max()))
if __name__=='__main__':
    v=check();(W.R/'wordmass_check.json').write_text(json.dumps(v,indent=2)+'\n');print(v)
