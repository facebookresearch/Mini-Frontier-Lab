# SPDX-License-Identifier: Apache-2.0
"""Lossless byte-plane storage of the frozen private BF16 weights."""
import struct,zlib
import numpy as np
import torch
SUFFIX='.__bf16_planes'
def encode(t):
    # BF16's low byte is mostly mantissa; its high byte shares exponents.
    a=t.detach().cpu().contiguous().view(torch.uint8).numpy().reshape(-1,2)
    header=struct.pack('<4sB','Q35B'.encode(),t.ndim)+struct.pack('<'+'I'*t.ndim,*t.shape)
    packed=header+zlib.compress(a.T.tobytes(),3)
    return torch.from_numpy(np.frombuffer(packed,dtype=np.uint8).copy())
def decode(payload):
    buf=memoryview(payload.detach().cpu().contiguous().numpy())
    if bytes(buf[:4])!=b'Q35B':raise ValueError('invalid private drafter tensor header')
    n=buf[4];shape=struct.unpack_from('<'+'I'*n,buf,5)
    data=np.frombuffer(zlib.decompress(buf[5+4*n:]),dtype=np.uint8).reshape(2,-1)
    a=data.T.copy(order='C')
    return torch.from_numpy(a).view(torch.bfloat16).view(shape)
def main():
    import argparse
    from safetensors import safe_open
    from safetensors.torch import save_file
    p=argparse.ArgumentParser();p.add_argument('src');p.add_argument('out');a=p.parse_args()
    dst={};before=after=0
    with safe_open(a.src,framework='pt') as f:
        for name in f.keys():
            t=f.get_tensor(name);before+=t.numel()*t.element_size()
            if t.dtype==torch.bfloat16 and t.numel()>=32768:
                packed=encode(t)
                if packed.numel()<t.numel()*2:
                    if not torch.equal(t.view(torch.int16),decode(packed).view(torch.int16)):raise RuntimeError(name)
                    t=packed;name+=SUFFIX
            dst[name]=t;after+=t.numel()*t.element_size()
    save_file(dst,a.out,metadata={'format':'pt'})
    print('payload bytes',before,'to',after,flush=True)
if __name__=='__main__':main()
