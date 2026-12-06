python3 - <<'PY'
from pathlib import Path
import json
for name in ['readback.py','synth_pack.py']:
 p=Path(name);p.write_text(p.read_text().replace('readback.so','libreadback.so'))
p=Path('scheduler.json');j=json.loads(p.read_text());j['prior']['archive']=16;j['pair'].append('archive');p.write_text(json.dumps(j))
p=Path('select_rules.py');s=p.read_text().replace("'releng':.60","'releng':.60,'archive':.76");p.write_text(s)
p=Path('blind.py');s=p.read_text().replace("'synth':'/work/recover.py'","'synth':'/work/recover.py','archive':'/work/portable.py'");p.write_text(s)
PY
true
cat > repair_special.py <<'PY'
"""Repair native calibration authors and real binary adapters after differential replay."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,os,re,sys,json,traceback,random
from pack import R,write,sections
from sample import read
from api import chat
from modwrite import code
def synth(w,r):
 n=w.name;p=R/'raw'/(n+'.txt');orig=p.read_text();err=(w/'error').read_text();h=w/('repair-'+str(r));h.mkdir(exist_ok=True)
 msg="A real compilation, native readback or general symbolic inversion failed. Repair the actual underlying cause(s). Keep the original substantive problem, not a simplified toy. Preserve the substantive real measurement and rich probes. Strictly follow the bounded portable Python syntax in the system specification (use explicit loops, scalar locals, zeros(length), and choose for symbolic switches). Prefer a uniquely informative but indirect set of probes and piecewise-affine constraints. For brittle/hard nonlinear constraints, reformulate the physical readback using known coefficients to keep integer solving tractable. If the provider omitted sections, supply them. Return the COMPLETE 3 sections with exact markers. No other text.\nActual evidence:\n"+err[-1850:]+'\nAuthor draft:\n'+orig[:54000]
 try:
  s,*_=chat([dict(role='system',content=(R/'prompts/synth').read_text()),dict(role='user',content=msg)],'d',13500,.32,True,budget=2700)
  sc=sections(s);assert code(sc['CONTRACT'],'measure') and code(sc['PROFILE'],'make') and len(sc['OVERVIEW'])>80
  write(h/'original',orig);write(h/'issue',err);tmp=p.with_suffix('.synfix');tmp.write_text(s);tmp.replace(p)
  print(time.strftime('%H:%M:%S'),'synth repair',n,flush=True)
 except Exception as e:print('synth repair error',n,str(e)[:150],flush=True)
def bridge(w,r):
 n=w.name;p=R/'cand'/n;err=(w/'pack.err').read_text()
 if not p.is_dir():return
 if 'source description does not round-trip' in err or 'public legacy data model' in err or 'read_source.py' in err or 'legacy.py' in err and 'device.py' not in err:side='source'
 else:side='target'
 s1=w/(side+'.public.py');s2=w/(side+'.inverse.py')
 if not s1.exists() or not s2.exists():return
 orig=[s1.read_text(),s2.read_text()]
 pub=p/'environment/work';ref=(p/'solution/solve.sh').read_text()
 main=pub/('runtime.py' if (pub/'runtime.py').is_file() else 'semantics.py')
 data='The actual parent contract:\n'+main.read_text()+'\nComplete correct result producer:\n'+ref+'\nData shapes and sample value:\n'+(pub/'profiles.py').read_text()[:14000]+'\n'+(pub/'example.json').read_text()[:1700]+'\n'+(pub/'example-result.json').read_text()[:2200]+'\nAdapter code in error:\nPUBLIC:\n'+orig[0]+'\nINVERSE:\n'+orig[1]+'\nObserved integration failure:\n'+err[-2200:]
 prefix='Repair the source writer and reader for a TOTAL faithful byte round trip for all supported logical objects.' if side=='source' else 'Repair the downstream image reader and emitter. They must reproduce the EXACT JSON witness from the given parent result producer, with its actual field types, ordering and complete integer ranges. Never guess it from a shape preview. Implement a real reversible domain-specific native representation; avoid mistaking missing/default fields or dropping meaningful values.'
 try:
  s,*_=chat([dict(role='system',content=(R/'prompts'/('bridge-'+side)).read_text()+'\n'+prefix+' Return correct complete === CONTRACT === and === PROGRAM === sections only.'),dict(role='user',content=data)],'d',14800,.3,True,budget=3000)
  sc=sections(s);k1,k2=('encode','load_input') if side=='source' else ('read_image','emit_image')
  a=code(sc['CONTRACT'],k1);b=code(sc['PROGRAM'],k2);assert a and b and (side!='source' or 'def valid(' in a)
  hist=w/('fix-'+str(r));hist.mkdir(exist_ok=True);write(hist/'old-public',orig[0]);write(hist/'old-inverse',orig[1]);write(hist/'error',err)
  write(s1,a);write(s2,b);print(time.strftime('%H:%M:%S'),'adapter repair',n,side,flush=True)
 except Exception as e:print('adapter repair error',n,side,str(e)[:160],flush=True)
def main():
 seen=set();pend={};rng=random.Random(874)
 with ThreadPoolExecutor(29) as ex:
  while not (R/'SPECIAL_STOP').exists():
   pend={k:v for k,v in pend.items() if not v.done()};opt=[]
   for dir,errname,act,suf,hist in [('synth','error',synth,'','repair-*'),('bridge','pack.err',bridge,'-migration','fix-*')]:
    for f in (R/dir).glob('*/'+errname):
     w=f.parent;n=w.name
     if (R/'cand'/(n+suf)).exists() or n in pend or len(list(w.glob(hist)))>=3:continue
     k=(n,f.stat().st_mtime_ns)
     if k in seen or time.time()-f.stat().st_mtime<5:continue
     if dir=='synth' and 'PyInit_readback' in f.read_text():continue
     opt.append((rng.random(),k,w,act,len(list(w.glob(hist)))+1))
   opt.sort(key=lambda x:x[0])
   for _,k,w,fn,r in opt[:max(0,29-len(pend))]:seen.add(k);pend[k[0]]=ex.submit(fn,w,r)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 -m py_compile repair_special.py synth_pack.py
