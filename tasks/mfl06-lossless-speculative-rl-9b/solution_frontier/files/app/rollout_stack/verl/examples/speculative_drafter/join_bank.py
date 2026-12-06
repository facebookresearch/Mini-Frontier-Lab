"""Join independently sampled policy histories by request, position, and token
IDs on both sides of the anchor. Keep only complete continuation labels."""
import argparse,json,collections
from pathlib import Path
import numpy as np
from safetensors.numpy import load_file,save_file

def main():
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path);p.add_argument('rank',type=int)
    a=p.parse_args();dst=a.root/'anchors';dst.mkdir(exist_ok=True)
    mapping={}
    for f in sorted((a.root/'data/trajectories').glob(f'rep{a.rank}_b*.json')):
        for row in json.loads(f.read_text())['rows']:
            seq=np.asarray(row['prompt_ids']+row['output_ids'],np.int32)
            mapping[row['request']]=(int(row['rid'].split('-')[0]),seq,len(row['prompt_ids']))
    group=collections.defaultdict(list);bad=0;kept=0;keys=('a','token','latent','ids','weights')
    for f in sorted((a.root/'data/trajectories'/f'trace{a.rank}').glob('*.safetensors')):
        z=load_file(f)
        for req in np.unique(z['req']):
            if int(req) not in mapping:continue
            rid,seq,pl=mapping[int(req)]
            ii=np.flatnonzero(z['req']==req);pos=z['a'][ii]
            ii=ii[(pos>=pl-1)&(pos<len(seq)-9)]
            if not len(ii):continue
            pos=z['a'][ii];ok=(z['previous'][ii]==seq[pos])&(z['latest'][ii]==seq[pos+1])
            bad+=int((~ok).sum());ii=ii[ok]
            if len(ii):group[rid].append(tuple(z[k][ii].copy() for k in keys))
    for rid,rows in group.items():
        cols=[np.concatenate(c) for c in zip(*rows)]
        _,ix=np.unique(cols[0],return_index=True)
        tmp=dst/f'{rid:06}.tmp'
        save_file({k:arr[ix] for k,arr in zip(keys,cols)},str(tmp))
        tmp.replace(tmp.with_suffix('.safetensors'));kept+=len(ix)
    print('rank',a.rank,'requests',len(group),'verified anchors',kept,'dropped mismatches',bad,flush=True)
    if not kept:raise RuntimeError('no verified anchors')
if __name__=='__main__':main()
