from pathlib import Path
import sys,importlib.util,random,json,os,statistics
sys.path.insert(0,'/work');sys.path.insert(0,'/tests/spec')
import profiles
import readback
p=Path('/work')/os.environ['ENTRY'];m=importlib.util.spec_from_file_location('solver',p);module=importlib.util.module_from_spec(m);m.loader.exec_module(module)
src=module.c_equations('/work/readback.c');model=module.Model(src,True);rng=random.Random(765249)
count=0
for i in range(8):
 j=profiles.make(rng.randrange(1<<62),1+i%4);c=j['config'];lo=j['lo'];hi=j['hi']
 for x in [j['planted'],lo,hi,[rng.randint(a,b) for a,b in zip(lo,hi)]]:
  for q in rng.sample(j['probes'],min(len(j['probes']),13)):
   a=model.measure(x,q,c);b=readback.reading(x,q,c)
   if a!=b:raise ValueError(f'C-derived evaluator disagrees on probe: {a}!={b}')
   count+=1
assert count>=32
print(json.dumps({'differential_native_values':count}))
