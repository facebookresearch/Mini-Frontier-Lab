"""Load an ICU 72 rule source through the public C API. All indices returned by the boundary host are UTF-16 code units."""
import ctypes as C,json,sys
from pathlib import Path
import model
P=C.c_void_p;S=C.c_int32;U=C.c_uint16;B=C.c_uint8;LIB=C.CDLL('libicui18n.so.72')
def fn(n,t,*args):
 f=getattr(LIB,n+'_72');f.restype=t;f.argtypes=list(args);return f
def buf(t):
 b=t.encode('utf-16-le');return (U*(len(b)//2+1)).from_buffer_copy(b+b'\0\0'),len(b)//2
def ck(e):
 if e.value>0:raise ValueError('ICU status '+str(e.value))
def sortgroups(rules,j):
 op=fn('ucol_openRules',P,C.POINTER(U),S,S,S,P,C.POINTER(S));sk=fn('ucol_getSortKey',S,P,C.POINTER(U),S,C.POINTER(B),S);close=fn('ucol_close',None,P)
 t,l=buf(rules);e=S(0);h=op(t,l,17,j['strength'],None,C.byref(e));ck(e)
 try:
  acc={}
  for i,(name,number) in enumerate(j['labels']):
   a,l=buf(name+'#'+number);k=sk(h,a,l,None,0);result=(B*k)();assert sk(h,a,l,result,k)==k
   acc.setdefault(bytes(result),[]).append(i)
  return [acc[k] for k in sorted(acc)]
 finally:close(h)
def boundaries(rules,j):
 op=fn('ubrk_openRules',P,C.POINTER(U),S,C.POINTER(U),S,P,C.POINTER(S));close=fn('ubrk_close',None,P);first=fn('ubrk_first',S,P);step=fn('ubrk_next',S,P);status=fn('ubrk_getRuleStatus',S,P)
 t,l=buf(rules);a,n=buf(j['text']);e=S(0);h=op(t,l,a,n,None,C.byref(e));ck(e)
 try:
  assert first(h)==0;out=[]
  while True:
   v=step(h)
   if v==-1:break
   out.append([v,status(h)])
  return out
 finally:close(h)
def render(path,job):
 rules=Path(path).read_text()
 return (sortgroups if model.MODE=='collator' else boundaries)(rules,job)
if __name__=='__main__':print(json.dumps(render(sys.argv[1],json.loads(Path(sys.argv[2]).read_text())),ensure_ascii=False))
