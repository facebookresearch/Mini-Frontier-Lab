cat > wrap_audit.py <<'PY'
"""Measure whether the literal, public direct evaluation is sufficient for the final deployment workload."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from select_rules import geth
from blind import probe
import json,time,random,re
D=R/'wrapper-proof';D.mkdir(exist_ok=True)
def job(n,st):
 p=R/'cand'/n;h=st['hash'];f=st['fam'];w=D/n;w.mkdir(exist_ok=True)
 try:
  instr=(p/'instruction.md').read_text();pub=p/'environment/work';files=[pub/'semantics.py',pub/'baseline.py',pub/'direct.py'];mod=next(x for x in files if x.is_file());func=next(x for x in ['evaluate','compute','report','run'] if re.search(r'(?m)^def '+x+r'\(',mod.read_text()));assert '/work/compute.py' in instr,(mod,func)
  ans='import sys,json\nfrom '+mod.stem+' import '+func+'\nprint(json.dumps('+func+'(json.load(open(sys.argv[1]))),allow_nan=False))\n';t=time.monotonic();status,why=probe(p,ans,'/work/compute.py');rec=dict(task=n,hash=h,family=f,status=status,adapter=ans,seconds=round(time.monotonic()-t,2),evidence=why[-450:]);
  if dg(p)==h:write(w/(h+'.json'),json.dumps(rec));print(time.strftime('%H:%M:%S'),f,n,status,flush=True)
 except Exception as e:write(w/(h+'.error'),str(e)[-260:])
def main():
 rows=[];rng=random.Random(327)
 for z in (R/'stats').glob('*.json'):
  s=read(z);n=z.stem;h=s.get('hash');f=s.get('fam')
  if f in ('fast','stress','field-fast') and h and geth('adm',n,h).get('ok') and not (D/n/(h+'.json')).is_file():rows.append((4*(Path('/app/output/tasks')/n).is_dir()+1*(f=='field-fast')+rng.random(),n,s))
 with ThreadPoolExecutor(9) as ex:list(ex.map(lambda a:job(a[1],a[2]),sorted(rows,reverse=True)))
if __name__=='__main__':main()
PY
python3 -u wrap_audit.py > logs/wrapper-proof 2>&1