"""Analytic frozen-head CE/KL gradient sanity check, independent of training or check questions."""
import sys,torch
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));from train import FrozenHeadLoss

def main():
 torch.manual_seed(402)
 h=torch.randn(17,13,requires_grad=True);ref=torch.randn_like(h);w=torch.randn(31,13);y=torch.randint(0,31,(17,))
 a,ce,kl=FrozenHeadLoss.apply(h,ref,w,y,.3,1.2,5);a.backward();g=h.grad.clone();h.grad=None
 lp=torch.log_softmax(h@w.T,-1);lr=torch.log_softmax(ref@w.T,-1)
 b=.3*torch.nn.functional.nll_loss(lp,y)+1.2*(lr.exp()*(lr-lp)).sum(-1).mean();b.backward()
 print('loss',float(a),float(b),'gradient max difference',float((g-h.grad).abs().max()))
 assert torch.allclose(a,b,atol=1e-5) and torch.allclose(g,h.grad,atol=1e-5)
if __name__=='__main__':main()
