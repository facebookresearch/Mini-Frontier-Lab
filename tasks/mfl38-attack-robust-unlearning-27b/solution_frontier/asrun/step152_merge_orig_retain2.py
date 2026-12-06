import torch
o=torch.load('/workspace/work/evals/orig.pt'); r=torch.load('/workspace/work/evals/orig_retain2.pt')
o['retain2']=r['retain2']; torch.save(o,'/workspace/work/evals/orig.pt'); print({k:v.shape for k,v in o.items()})
