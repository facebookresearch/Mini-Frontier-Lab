import sys, torch, glob, json
sys.path.insert(0,'/app/work')
from common import fve
d=sys.argv[1]
parts=[torch.load(f) for f in sorted(glob.glob(d+'/rank*.pt'))]
T=torch.cat([p['target'] for p in parts]); PA=torch.cat([p['pred_av'] for p in parts]); PT=torch.cat([p['pred_teacher'] for p in parts])
mean=T.mean(0,keepdim=True)
cos=lambda a,b: torch.nn.functional.cosine_similarity(a,b,dim=-1).mean().item()
print(json.dumps({'n':len(T),'fve_av':fve(PA,T,mean),'fve_teacher':fve(PT,T,mean),'cos_av':cos(PA,T),'cos_teacher':cos(PT,T),
  'mean_norm2':float(mean.square().sum()), 'mean_len':sum(len(t) for p in parts for t in p['tokens'])/len(T)}))
