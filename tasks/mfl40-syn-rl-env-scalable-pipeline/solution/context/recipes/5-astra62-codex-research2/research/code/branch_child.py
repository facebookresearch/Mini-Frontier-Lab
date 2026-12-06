"""Record source-level line transitions of the actual authored implementation on one CLI invocation."""
import os,sys,json
from pathlib import Path
p='/ref/impl.py';v=compile(Path(p).read_bytes(),p,'exec');output=os.environ.pop('EDGE_OUTPUT')
edges=set();fns=set();prev={};depth=0;peak=0
def trace(frame,event,arg):
 global depth,peak
 if frame.f_code.co_filename!=p:return None
 key=id(frame)
 if event=='call':
  depth+=1;peak=max(peak,depth);prev[key]=0;fns.add(frame.f_code.co_name);return trace
 if event=='line':
  edges.add((prev.get(key,0),frame.f_lineno));prev[key]=frame.f_lineno
 elif event=='return':
  depth-=1;prev.pop(key,None)
 return trace
sys.argv[0]=os.environ['CLI_NAME'];sys.settrace(trace)
try:exec(v,{'__name__':'__main__','__file__':p,'__package__':None,'__builtins__':__builtins__})
finally:
 sys.settrace(None);Path(output).write_text(json.dumps([list(edges),sorted(fns),peak]))
