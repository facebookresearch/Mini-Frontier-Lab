"""Check the original pickle/SHA-256 prefix hash against the compiled accelerator."""
import sys,os,hashlib,pickle,random,time,statistics,gzip,json
from pathlib import Path
from pathlib import Path
import sys
base=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(base/'profiles'/'h200'),str(base/'python')]

from hopper_hash import fast_chain
import tempfile
_tmp=tempfile.TemporaryDirectory()
os.environ["DSV41_OVERLAY_DIR"]=_tmp.name
f=fast_chain();assert f is not None
def baseline(ids,parent,st,end,width,look):
    old=parent;ys=[]
    for pos in range(st,end,width):
        extra=(None,*ids[pos+width:pos+width+look]) if look else None
        old=hashlib.sha256(pickle.dumps((old,tuple(ids[pos:pos+width]),extra),5)).digest()
        ys.append(old)
    return ys
r=random.Random(9451)
for width in (1,2,3,4,7,16,64,128,256,1024):
    for look in (0,1,2,3,4,9,16):
        a=r.choices([0,-1,1,254,255,256,257,65535,65536,-255,-654321,2**31-1,-2**31,128799],k=width*15+look)
        prev=r.randbytes(32);args=(a,prev,2*width,15*width,width,look)
        assert baseline(*args)==f(*args),(width,look)
for v in (False,True,0.5,None,2**33,-2**67,2**998,'24'):
    assert f([1,2,v,4],bytes(32),0,4,4,0) is None
for args in (([1],bytes(32),0,100,1,0), ([1]*30,bytes(32),0,4,0,1),([1]*35,b'x'*31,0,2,1,2)):
    assert f(*args) is None

print("PASS identical prefix digest chains; unsupported inputs returned to Python")
