"""Annotate draft training positions with dynamic causal retrieval candidates."""
import argparse,ctypes,json
from pathlib import Path
import numpy as np
from safetensors.numpy import save_file
def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path);p.add_argument('--output',type=Path);p.add_argument('--anchors',type=Path);p.add_argument('work',type=Path);a=p.parse_args();w=a.work
    lib=ctypes.CDLL(str(w/'retrieve.so'));i32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
    lib.dynamic_retrieve.argtypes=[i32,ctypes.c_int,i32,ctypes.c_int,ctypes.c_int,
             np.ctypeslib.ndpointer(dtype=np.int16,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS')]
    dest=a.output or w/'lookup';dest.mkdir(exist_ok=True);D=8;stride=6
    count=np.zeros((D,3)); short=0
    for f in sorted((a.data or w/'data/trajectories').glob('rep*_b*.json')):
        for r in json.loads(f.read_text())['rows']:
            rid=int(r['rid'].split('-')[0]);dst=dest/f'{rid:06}.safetensors'
            if dst.exists():continue
            ids=np.array(r['prompt_ids']+r['output_ids'],dtype=np.int32)[:22528]
            s=len(r['prompt_ids'])-1;anc=np.arange(s+rid%stride,len(ids)-D-1,stride,dtype=np.int32)
            if a.anchors:
                from safetensors import safe_open
                fpos=a.anchors/dst.name
                if not fpos.exists():continue
                with safe_open(fpos,framework='np') as fi:anc=fi.get_tensor('a')
            if not len(anc):continue
            dist=np.zeros((len(anc),D,8),np.int16);ms=np.zeros_like(dist,dtype=np.uint8)
            lib.dynamic_retrieve(ids,len(ids),anc,len(anc),D,dist,ms)
            t=anc[:,None,None]+1+np.arange(D)[None,:,None]
            u=t-dist
            y=ids[anc[:,None]+2+np.arange(D)]
            hit=(ids[np.minimum(u+1,len(ids)-1)]==y[:,:,None])&(ms>0)
            count[:,0]+=len(anc);count[:,1]+=hit.any(-1).sum(0);count[:,2]+=(hit&(ms>=3)).any(-1).sum(0)
            tmp=dst.with_suffix('.tmp')
            save_file({'near':dist,'match':ms},str(tmp));tmp.replace(dst)
        if count[0,0]>0:print(f.name,'anchors',int(count[0,0]),'next token present',np.round(count[:,1]/count[:,0],3),'with suffix >=3',np.round(count[:,2]/count[:,0],3),flush=True)
if __name__=='__main__':main()
