"""Exact field-unit control, replay and acceptance rules. Numbers are signed integers throughout."""
import ctypes as C
from pathlib import Path
def bind(path):
    w=C.c_int64;fn=C.CDLL(str(path)).measurement;fn.argtypes=[C.POINTER(w),w]*3;fn.restype=w
    def cell(s,a,t,j,c):
        vs=[list(s)+[a],[t,j],c];args=[]
        for v in vs:args.extend([(w*len(v))(*v),len(v)])
        return int(fn(*args))
    return cell
def advance(states,configs,a,t,cell):
    nexts=[];cost=0
    for s,c in zip(states,configs):
        if cell(s,a,t,-1,c)==0:return None
        price=cell(s,a,t,-2,c)
        if price<0:return None
        cost+=price
        nexts.append([cell(s,a,t,j,c) for j in range(len(s))])
    return nexts,cost
def clips(states,checks,after):
    return all(lo<=states[u][j]<=hi for t,u,j,lo,hi in checks if t==after)
def accepts(book,commands,cell):
    menus=book['menus']
    if not isinstance(commands,list) or len(menus)!=len(commands) or any(type(a)!=int or a not in menu for a,menu in zip(commands,menus)):return False
    states=[u['initial'] for u in book['units']];cs=[u['config'] for u in book['units']]
    used=0
    if not clips(states,book['windows'],0):return False
    for t,a in enumerate(commands):
        nxt=advance(states,cs,a,t,cell)
        if nxt is None:return False
        states,price=nxt;used+=price
        if not clips(states,book['windows'],t+1) or used>book['budget']:return False
    return True
if __name__=='__main__':
    import json,sys
    book,plan=[json.loads(Path(n).read_bytes()) for n in sys.argv[1:]]
    ok=accepts(book,plan,bind(Path(__file__).with_name('libtwin.so')));print('valid' if ok else 'invalid');raise SystemExit(0 if ok else 1)
