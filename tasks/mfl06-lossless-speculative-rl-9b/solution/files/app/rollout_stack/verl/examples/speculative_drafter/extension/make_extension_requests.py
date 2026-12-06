"""Take fresh training rows and fork long histories of the *open* policy, before new draws.

Preserve the held-out prompt-ID fold. Path lengths on the earlier, independent
boundary wave estimate which capped training trajectories are expensive.
"""
import json,random,sys
from pathlib import Path
from safetensors import safe_open
w=Path(sys.argv[1]);out=w/'extension/requests.json';fresh=json.loads(out.read_text())
def trajectories(root):
 for f in sorted((root/'data/trajectories').glob('rep*_b*.json')):
  yield from json.loads(f.read_text())['rows']
stock={int(r['rid'].split('-')[0]) for r in trajectories(w)}
oldreq=json.loads((w/'data/requests.json').read_text())
fresh.extend(r for r in oldreq if int(r['rid'].split('-')[0]) not in stock)
earlier=set();capped=[]
for r in trajectories(w/'boundary'):
 k=int(r['rid'].split('-')[0]);earlier.add(k)
 if k%53==0 or len(r['output_ids'])!=20480:continue
 f=w/'boundary/anchors'/f'{k:06}.safetensors'
 if not f.is_file():continue
 with safe_open(f,framework='np') as z:n=z.get_slice('a').get_shape()[0]
 if n>0:capped.append((20480./(2*n),k,r))
keys=[int(r['rid'].split('-')[0]) for r in fresh]
if set(keys)&(stock|earlier) or len(keys)!=len(set(keys)) or len(fresh)!=5756:
 raise ValueError('unexpected overlap among training waves')
rng=random.Random(931)
capped.sort(key=lambda x:(x[0],x[1]))
nh=min(256,len(capped)*2//3);hard=capped[:nh]
tail=capped[nh:];rng.shuffle(tail);hard+=tail[:min(128,len(tail))]
extra=[]
for span,k,r in hard:
 for j,(lo,hi) in enumerate(((5152,8432),(10752,14624))):
  # This prefix was already emitted by the public base policy. From here
  # on vLLM runs a new independent conditional sample with a full verifier.
  n=rng.randrange(lo,hi);rid=k+(j+1)*530000
  extra.append(dict(rid=f'{rid}-tail',source=k,seed_length=n,max_new=20480-n,
             prompt_ids=r['prompt_ids']+r['output_ids'][:n]))
fresh+=extra;rng.shuffle(fresh)
out.write_text(json.dumps(fresh,separators=(',',':')))
print('new public rows',len(keys),'conditional continuations',len(extra),'source trajectories',len(hard),
      'selected source span range',round(min(x[0] for x in hard),3),round(max(x[0] for x in hard),3),flush=True)
