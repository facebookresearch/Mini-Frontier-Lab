"""Paired fixed-recipe diagnostics; follows the historical comparable-step rule."""
import argparse,ast,json,math
from pathlib import Path
import numpy as np
def flatten(x):
 if not isinstance(x,dict):return {}
 if 'timing_s/step' in x:return x
 for v in x.values():
  r=flatten(v)
  if r:return r
 return {}
def load(p):
 t=json.loads((p/'timing.json').read_text())
 rows=[flatten(json.loads(s)) for s in (p/'metrics.jsonl').read_text().splitlines()]
 print(p.name,'steps',len(rows),'first/full/maxGap',t['step_finish_seconds'][:1],t['run_seconds'],t['longest_logged_gap_after_first_s'])
 return t,rows
def key(rows,patterns):
 return next((k for pat in patterns for k in rows[0] if (k==pat or k.endswith('/'+pat))),None)
def main():
 p=argparse.ArgumentParser();p.add_argument('off',type=Path);p.add_argument('on',type=Path);p.add_argument('--out',type=Path,help='optional result path for a separate repeat comparison');a=p.parse_args()
 of,x=load(a.off);on,y=load(a.on)
 if not x or not y:return
 names=['timing_s/step','timing_s/gen','rollout_corr/kl','rollout_corr/k3_kl','response_length/mean','response_length/clip_ratio','critic/rewards/mean']
 names+=list(dict.fromkeys([k for k in x[0] if ('num_gen' in k or 'k3_kl' in k or 'rollout_kl' in k or 'acc/mean' in k or 'clip_ratio' in k and 'response' in k)]))
 gen=key(x,['num_gen_batches','num_gen_batch'])
 inds=[i for i in range(2,min(len(x),len(y))) if not gen or (max(x[i][gen],y[i][gen])<=1)]
 print('comparable steps',[i+1 for i in inds], 'gen_batches key',gen)
 result={'comparable_steps':[i+1 for i in inds],'key':gen}
 for k in dict.fromkeys(names):
  if k not in x[0] or k not in y[0]:continue
  o=np.asarray([r[k] for r in x],float);s=np.asarray([r[k] for r in y],float)
  if o.ndim!=1:continue
  d={'off_mean_updates_3_12':float(o[2:].mean()),'on_mean_updates_3_12':float(s[2:].mean()),'off_median_comparable':float(np.median(o[inds])),'on_median_comparable':float(np.median(s[inds]))}
  if k in ('timing_s/step','timing_s/gen') and len(inds):
   delta=np.log(o[inds]/s[inds]);d['paired_geomean_speedup']=float(np.exp(delta.mean()));rng=np.random.default_rng(451)
   boot=np.exp(rng.choice(delta,(20000,len(delta)),replace=True).mean(1));d['paired_bootstrap_95']=np.quantile(boot,[.025,.975]).tolist()
  print(k,*[(kk,round(v,7) if isinstance(v,float) else v) for kk,v in d.items()]);result[k]=d
 other=[]
 for label,rows,p in [('off',x,a.off),('on',y,a.on)]:
  nong=np.asarray([rows[i]['timing_s/step']-rows[i]['timing_s/gen'] for i in inds]);other.append(nong)
  result[label+'_nongen_mean_comparable']=float(nong.mean())
  ev=[]
  with (p/'train.log').open() as f:
   for line in f:
    mark="{'event': 'generation_batch_completed'"
    if mark in line:
     q=ast.literal_eval(line[line.index(mark):line.index('}',line.index(mark))+1])
     if q['update']>=3:ev.append(q)
  n=sum(q['trajectories'] for q in ev); nt=sum(q['generated_tokens'] for q in ev)
  result[label+'_all_rollouts']={'n':n,'tokens':nt,'mean_length':nt/n,'cap_fraction':sum(q['cap_hits'] for q in ev)/n}
  print(label,'all rollouts',result[label+'_all_rollouts'])
 delta=np.log(other[0]/other[1]);rng=np.random.default_rng(962)
 result['nongeneration_speedup']=float(np.exp(delta.mean()))
 result['nongeneration_bootstrap_95']=np.quantile(np.exp(rng.choice(delta,(20000,len(delta)),replace=True).mean(1)),[.025,.975]).tolist()
 print('outside generation paired',result['nongeneration_speedup'],result['nongeneration_bootstrap_95'])
 result['wall_speedup']=of['run_seconds']/on['run_seconds']
 (a.out or a.on/'paired_metrics.json').write_text(json.dumps(result,indent=1))
if __name__=='__main__':main()
