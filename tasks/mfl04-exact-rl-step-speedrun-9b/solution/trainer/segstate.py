"""Segment the long DeltaNet chains at already-required fork snapshots.
The two directions use the very same edge: forward hands its fp32 state
to all consumers, backward sums their adjoints before continuing.
"""
import numpy as np

def split(layout):
    off=layout['ch_off'];start=layout['h0_slot'];slot=layout['snap_of_chunk']
    old=layout['chunk_indices'][:,0]
    # Each fork snapshot is the state BEFORE its chunk. The preceding
    # segment produces that state, its continuation and child chains read it.
    cuts=np.union1d(off,np.flatnonzero(slot>=0));a,b=cuts[:-1],cuts[1:]
    seq=old[a];first=a==off[seq];last=b==off[seq+1]
    inputs=np.where(first,start[seq],slot[a])
    outputs=np.where(last,-1,slot[np.minimum(b,len(slot)-1)])
    owner=np.empty(layout['n_snap'],np.int32)
    ii=np.flatnonzero(outputs>=0);owner[outputs[ii]]=ii
    dep=np.zeros(len(a),np.int32)
    for i,j in enumerate(inputs):
        if j>=0:
            assert owner[j]<i
            dep[i]=dep[owner[j]]+1
    ix=np.lexsort((a,a-b,dep))
    boundaries=np.r_[0,np.flatnonzero(np.diff(dep[ix]))+1,len(ix)].astype(np.int32)
    return np.stack((a[ix],b[ix],inputs[ix],outputs[ix]),1).astype(np.int32),boundaries
