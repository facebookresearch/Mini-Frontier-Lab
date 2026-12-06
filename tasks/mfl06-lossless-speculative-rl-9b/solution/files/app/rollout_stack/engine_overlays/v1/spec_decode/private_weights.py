# SPDX-License-Identifier: Apache-2.0
"""Lossless byte-plane storage of the frozen private BF16 weights."""
import struct,zlib
import numpy as np
import torch
SUFFIX='.__bf16_planes'
def decode(payload):
    buf=memoryview(payload.detach().cpu().contiguous().numpy())
    if bytes(buf[:4])!=b'Q35B':raise ValueError('invalid private drafter tensor header')
    n=buf[4];shape=struct.unpack_from('<'+'I'*n,buf,5)
    data=np.frombuffer(zlib.decompress(buf[5+4*n:]),dtype=np.uint8).reshape(2,-1)
    a=data.T.copy(order='C')
    return torch.from_numpy(a).view(torch.bfloat16).view(shape)
