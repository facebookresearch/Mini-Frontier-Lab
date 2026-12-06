cat > resolve_v2.py <<'PY'
"""Second readers for case-joined/manual and detailed executable-spec reviews; patch confirmed documentary faults only."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json,time,re,sys,traceback,random,os,shutil,tempfile,hashlib
from pack import R,dg,write
from sample import read
from audit import material,getjson
from api import chat
from revise import rotate
D=R/'resolution';D.mkdir(exist_ok=True)
def second(n,h,which):
 p=R/'cand'/n;src=read(R/which/(n+'.json'));w=D/n;w.mkdir(exist_ok=True);f=w/(h+'-'+which+'.json')
 try:
  s=material(p);evidence={k:read(R/k/(n+'.json')) for k in ['adm','stats','probe','qa','confirm']}
  # Correct earlier mis-indexed fixture evidence. Already paired to actual generated case/step.
  if which=='spec2':
   cards=read(R/'cards'/(n+'.json'),[]);s+='\nAligned scenario cards:\n'+json.dumps(cards)[:50000]
  msg="""Decide if one or more of the supplied SPECIFIC alleged defects is real. Trace at least the strongest claim to the exact code and exercised data. Finite previews are not evidence of missing bytes. Do not override a concrete prose contradiction just because the reference passed its own tests. If the worker has a normative public program/writer/accept predicate, its finer semantic choices are visible. For a fully executable archive specification, check the domain summary/field guide against what the old executable does, including field and path names; the mere absence of an English translation for tiny details is not an issue when the normative implementation is supplied. Limit decisions to material observable requirements. Return JSON {"decision":"overturn" OR "prose" OR "code","proof":"show exactly what the strongest claim gets right or wrong","required_fixes":["confirmed defects and exact corrections"]}. Overturn only when all material criticism is false or irrelevant to the actual task. 'prose' means correct the documentation, 'code' means a reference, generator or comparator actually violates the stated task. No other decisions."""
  out,*_=chat([dict(role='system',content=msg),dict(role='user',content='Reviewer findings:\n'+json.dumps(src)+'\nExecution evidence:\n'+json.dumps(evidence)+'\nDelivered files:\n'+s[:174000])],'q',3900,.12,False,json_mode=True)
  j=json.loads(out);assert j['decision'] in ('overturn','prose','code') and len(j['proof'])>18
  j.update(hash=h,screen=which,ok=j['decision']=='overturn')
  write(f,json.dumps(j));print(time.strftime('%H:%M:%S'),n,which,j['decision'],flush=True)
 except Exception as e:print('resolve2 error',n,str(e)[:90],flush=True)
def patch(n,h,issues):
 p=R/'cand'/n;stats=read(R/'stats'/(n+'.json'));w=D/n;w.mkdir(exist_ok=True);stamp=w/(h+'-patch.json')
 try:
  docs={f.relative_to(p).as_posix():f.read_text() for f in [p/'instruction.md',p/'environment/work/FIELD_GUIDE.md'] if f.is_file()}
  msg="""A second maintainer verified an actual documentation discrepancy in the attached engineering package. Provide surgical exact textual replacements in instruction.md or environment/work/FIELD_GUIDE.md only. Fix every confirmed issue, including any other occurrence of the same false claim, but preserve interface, full supported cases, observable acceptance and complexity. Do not narrow the inputs just to fit buggy code or tests. Verify the correction directly against the real files. If a claim is spurious explain it; if the implementation truly needs changes return action=needs-code. Format JSON {"action":"patch" OR "unchanged" OR "needs-code","changes":[{"file":"exact path","old":"exact unique literal existing substring including punctuation","new":"replacement text"}],"why":"trace the correction to the actual program"}. Each old substring must occur exactly once in that file. Use the smallest useful replacement; prefer adding a missing exact rule next to the appropriate sentence. No new promises beyond public behavior."""
  mat=material(p)
  response,*_=chat([dict(role='system',content=msg),dict(role='user',content='Confirmed evidence:\n'+json.dumps(issues)+'\nEditable docs (exact strings):\n'+json.dumps(docs,ensure_ascii=False)+'\nTask files:\n'+mat[:145000])],'d',7900,.15,False,json_mode=True)
  j=json.loads(response);assert j['action'] in ('patch','unchanged','needs-code')
  if j['action']!='patch':write(stamp,json.dumps(j));return
  edits=j.get('changes');assert isinstance(edits,list) and 0<len(edits)<=18
  for x in edits:
   k=x['file'];old=x['old'];new=x['new'];assert k in docs and 2<=len(old)<13000 and docs[k].count(old)==1 and old!=new and len(new)<16000
   docs[k]=docs[k].replace(old,new,1)
  if dg(p)!=h:return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as t:
   d=Path(t)/'patched';shutil.copytree(p,d)
   for k,body in docs.items():write(d/k,body)
   if not rotate(p,d,h):return
  nh=dg(p);write(stamp,json.dumps(j));stats.update(hash=nh,prior=h,spec_patches=stats.get('spec_patches',0)+1,rev='verified-doc-errata');write(R/'stats'/(n+'.json'),json.dumps(stats))
  v=read(R/'probe'/(n+'.json'))
  if v.get('hash')==h:v.update(hash=nh,carried_from=h);write(R/'probe'/(n+'.json'),json.dumps(v))
  print(time.strftime('%H:%M:%S'),'corrected docs',n,len(edits),flush=True)
 except Exception as e:print('errata failure',n,str(e)[:160],flush=True)
def main():
 seen=set();counts={};pending={};other={};rng=random.Random(854)
 with ThreadPoolExecutor(12) as qx,ThreadPoolExecutor(27) as dx:
  while not (R/'RESOLVE2_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};other={k:f for k,f in other.items() if not f.done()};opts=[];fixes=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash')
    if not h or not (R/'cand'/n).is_dir():continue
    issues=[]
    for which in ('spec2','audit2'):
     rec=read(R/which/f.name);k=(n,h,which)
     if rec.get('hash')!=h or rec.get('ok')!=False:continue
     res=read(D/n/(h+'-'+which+'.json'))
     if not res and k not in pending and counts.get(k,0)<2:opts.append((rng.random()+.8*((Path('/app/output/tasks')/n).is_dir()),k))
     if res.get('decision')=='prose':issues.append(res)
    cf=read(R/'confirm'/f.name)
    if cf.get('hash')==h and cf.get('ok')==False and cf.get('kind')=='prose':issues.append(cf)
    k=(n,h)
    if issues and k not in other and counts.get(k,0)<2 and not (D/n/(h+'-patch.json')).is_file() and st.get('spec_patches',0)<4:
     if st['fam']=='manual' and st.get('manual_round',0)==0 and not (R/'manual-resolution'/n/(h+'.json')).is_file():continue
     fixes.append((rng.random(),k,issues))
   opts.sort(reverse=True);fixes.sort(reverse=True)
   for _,k in opts[:max(0,12-len(pending))]:counts[k]=counts.get(k,0)+1;pending[k]=qx.submit(second,*k)
   for _,k,issues in fixes[:max(0,27-len(other))]:counts[k]=counts.get(k,0)+1;other[k]=dx.submit(patch,*k,issues)
   time.sleep(4)
if __name__=='__main__':main()
PY
python3 - <<'PY'
from pathlib import Path
p=Path('select_rules.py');s=p.read_text().replace("'archive':.76","'archive':.76,'scan':.67,'stress':.62")
a=s.index(' if deep.get(');b=s.index('def branchscore',a);s=s[:a]+''' b=geth('audit2',n,h)
 for dr,j in [('spec2',deep),('audit2',b)]:
  if j.get('ok') is False:
   rv=read(R/'resolution'/n/(h+'-'+dr+'.json'))
   if rv.get('decision')!='overturn':return False,q,j
 if q.get('ok') is False and not(cf.get('ok') is True and cf.get('kind')=='none' and not cf.get('issues')):return False,q,cf
 if cf.get('ok') or deep.get('ok') or b.get('ok') or q.get('ok') or any(read(R/'resolution'/n/(h+'-'+dr+'.json')).get('decision')=='overturn' for dr in ('spec2','audit2')):return True,q,(deep or b or cf)
 return None,q,deep
'''+s[b:]
s=s.replace("if f=='bridge':return", """if f=='archive':
  sol=p/'solution/portable.py';return min(3.7,(sol.stat().st_size if sol.is_file() else 0)/6700)
 if f=='scan' or f=='synth':
  c=p/'environment/work/readback.c';return min(3.5,.8+max(0,(c.stat().st_size if c.is_file() else 0)-1250)/1950)
 if f=='bridge':return""")
s=s.replace("if b.get('state')=='fail':odds+=.72","""if st.get('archive_docs'):odds+=.13
  if fam=='archive' and not st.get('archive_docs'):odds-=.45
  if st.get('extended'):odds+=.35
  if st.get('separation'):odds+=.69
  if fam=='stress' and st.get('outside_budget',0)>=2:odds+=.22
  if b.get('state')=='fail' and fam!='archive':odds+=.72""")
p.write_text(s)
p=Path('metrics.py');s=p.read_text().replace("'archive-draft','releng'","'archive-draft','releng','scan','stress'");p.write_text(s)
p=Path('scheduler.json');import json;j=json.loads(p.read_text());j['prior'].update(scan=17,stress=15);j['pair']+=['scan','stress'];p.write_text(json.dumps(j))
PY
python3 -m py_compile select_rules.py resolve_v2.py metrics.py
ps -C python3 -o pid=,args= | awk '$2=="python3" && ($4=="curate.py" || $4=="metrics.py") {print $1}' | xargs -r kill
