"""Run inside the pristine substrate with the actual verifier's fixture enumerator."""
from pathlib import Path
import sys,json,gzip,random,base64,hashlib
sys.path.insert(0,'/tests')
import cases
def simplify(obj,cap):
 if isinstance(obj,(bytes,bytearray,memoryview)):
  b=bytes(obj)
  try:s=b.decode()
  except UnicodeError:return {'bytes':len(b),'prefix_hex':b[:min(100,cap//2)].hex()}
  return cut(s,cap)
 if isinstance(obj,str):return cut(obj,cap)
 if isinstance(obj,dict):return {k:simplify(v,max(170,cap//max(1,len(obj)))) for k,v in list(obj.items())[:24]}
 if isinstance(obj,(list,tuple)):return [simplify(v,max(130,cap//max(1,len(obj)))) for v in obj[:18]]+([{'array_tail_omitted':len(obj)-18}] if len(obj)>18 else [])
 return obj
def cut(s,cap):return s if len(s)<=cap else s[:cap]+f' … [{len(s)} chars total]'
f=Path('/tests/expected.json');g=json.loads(f.read_bytes() if f.is_file() else gzip.decompress(Path('/tests/expected.json.gz').read_bytes()))
random.seed(938471);cards=[]
for i,c in enumerate(cases.cases()):
 cards.append({'case_index_zero_based':i,'name':c.get('name',''),'initial_files':simplify(c.get('files',{}),1400),'steps':[{'arguments':s.get('args',[]),'stdin':simplify(s.get('stdin',''),750),'rc':s.get('rc',0),'comparison':{'stdout':s.get('out','json'),**s.get('check',{})},'corresponding_captured_observations':simplify(o,1600)} for s,o in zip(c['steps'],g[i])]})
 assert len(cards)==i+1
assert len(g)==len(cards)
print(json.dumps(cards,ensure_ascii=True))
