import sys,os,json
from pathlib import Path
w=Path.cwd();seen=set();prog='/usr/local/bin/'+os.environ['APP'];source=compile(Path(prog).read_bytes(),prog,'exec');f=open(os.environ['LOG'],'w')
def trace(ev,args):
 if ev=='open' and isinstance(args[0],(str,bytes)) and ((args[1] is not None and ('r' in args[1] or '+' in args[1])) or (args[1] is None and int(args[2])&os.O_ACCMODE!=os.O_WRONLY)):
  name=os.fsdecode(args[0]);p=Path(name)
  try:k=(w/p).relative_to(w).as_posix()
  except ValueError:return
  seen.add(k)
sys.argv[0]=prog;sys.addaudithook(trace)
try:exec(source,{'__name__':'__main__','__file__':prog,'__builtins__':__builtins__})
finally:json.dump(sorted(seen),f);f.close()
