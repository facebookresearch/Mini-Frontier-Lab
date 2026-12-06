"""Repair only public demo differences with a demonstrated root substitution or newline-equivalence proof."""
from pathlib import Path
import time,os,json,tempfile,shutil,hashlib
from pack import R,dg,write
from sample import read
from revise import rotate
def apply(n,st,j):
 h=st['hash'];p=R/'cand'/n;hist=R/'demo-history'/n;hist.mkdir(exist_ok=True)
 wrong=[c for c in j['cases'] if c.get('issues')];assert wrong
 if any(len(c.get('issues',[]))!=len(c.get('edits',[])) for c in wrong):return False
 with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
  d=Path(td)/'task';shutil.copytree(p,d)
  for c in wrong:
   f=d/'environment/work'/c['doc'];src=f.read_text()
   for old,new,reason in c['edits']:
    assert old in src;src=src.replace(old,new,1)
   if any(k=='scratch' for _,_,k in c['edits']):src=src.replace('# Worked example\n','# Worked example\n\nIn the expected observations below, `{{WORKDIR}}` represents the absolute path of your scratch directory (the value of `pwd` after the indicated cd).\n',1)
   write(f,src)
  instr=d/'instruction.md';write(instr,instr.read_text().rstrip()+'\n\nThe worked examples document any scratch-directory substitutions and byte-level line-ending conventions inline.\n')
  if dg(p)!=h or not rotate(p,d,h):return False
 nh=dg(p);st.update(hash=nh,prior=h,example_repairs=st.get('example_repairs',0)+1);write(R/'stats'/(n+'.json'),json.dumps(st));write(hist/(h+'.json'),json.dumps(j));v=read(R/'probe'/(n+'.json'))
 if v.get('hash')==h:v.update(hash=nh,carried_from=h);write(R/'probe'/(n+'.json'),json.dumps(v))
 print(time.strftime('%H:%M:%S'),'proved demo errata',n,len(wrong),flush=True);return True
def main():
 seen=set()
 while not (R/'DEMO_REPAIR_STOP').exists():
  for f in (R/'demorun').glob('*.json'):
   j=read(f);n=f.stem;st=read(R/'stats'/f.name);h=j.get('hash');sig=hashlib.sha256(f.read_bytes()).hexdigest()
   if j.get('ok') is not False or h!=st.get('hash') or (n,h,sig) in seen or st.get('example_repairs',0)>=3:continue
   seen.add((n,h,sig))
   try:apply(n,st,j)
   except Exception as e:print('demo fix',n,str(e)[:150],flush=True)
  time.sleep(6)
if __name__=='__main__':main()
