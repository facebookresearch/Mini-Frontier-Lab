mkdir -p /tmp/lab/manual/{raw,candidates,work,meta,progress}
cp /app/context/recipes/1-fable-cc-context/forge/{package.py,driver.tpl,sections.py,capture.py,capture_extra.py,cli_prompt_hard} /tmp/lab/manual
cp /tmp/lab/api.py /tmp/lab/manual/api.py
python3 - <<'PY'
from pathlib import Path
p=Path('/tmp/lab/manual/api.py');p.write_text(p.read_text().replace('/tmp/forge','/tmp/lab/manual'))
p=Path('/tmp/lab/manual/capture.py');s=p.read_text().replace('demo=None','demo=None\nsmall=[]').replace('    if not i:', '''    if i and len(small)<3:
        item=example(fixture)
        if len(json.dumps(item))+len(json.dumps(expected[-1]))<6500:small.append([i,item])
    if not i:''').replace('expected=expected,demo=demo','expected=expected,demo=demo,small=small');p.write_text(s)
p=Path('/tmp/lab/manual/package.py');s=p.read_text().replace("    write(tests/'test.sh',TESTSH,0o755)", """    for k,(i,ex) in enumerate(cap.get('small',[]),1):
        exdir=env/'work'/('case-'+str(k))
        make_example(exdir,slug,ex,cap['expected'][i])
        doc=(exdir/'EXAMPLE.md').read_text().replace('/work/example', '/work/case-'+str(k)+'/example')
        write(exdir/'EXAMPLE.md',doc)
    write(tests/'test.sh',TESTSH,0o755)""").replace("sec['TICKET'].rstrip()+ACCEPT.replace('{slug}',slug)","sec['TICKET'].rstrip()+ACCEPT.replace('{slug}',slug)+(('\\nAdditional worked cases: '+', '.join('`/work/case-'+str(k+1)+'/EXAMPLE.md`' for k in range(len(cap['small'])))+'.\\n') if cap.get('small') else '')")
p.write_text(s)
PY
cat >> /tmp/lab/manual/cli_prompt_hard <<'EOF'

Additional field policy: Prefer substantive engineering and real data structures, e.g. a utility that performs an entire multi-stage artifact transformation (decode, reconcile a nontrivial change, rebuild or query). Keep it an authentic local operation. The difficult part should survive after the user sees FOUR genuinely illustrative worked input/output cases. Design the first four cases as small explanatory handoffs, and the rest as larger novel combinations. Include actual bytes or realistic typed fields, not gratuitous JSON event simulations. For each output field specify a mathematical meaning independent of how the reference happens to compute it; don't hide a special default on empty rows, tie/endpoint convention, growth direction, or iteration order. If applicable, ship a short precise public input grammar/decision table IN THE TICKET. Keep unrelated concerns out of the assignment. If some valid outputs are equivalent, use semantic comparison and canonicalize only when the application needs it; select one natural convention and state it. Every algorithm branch in valid cases must have an explicit corresponding rule in the user-facing contract. Never depend on hash order, system locale, host time, hidden filenames or third-party libraries. No security, offense, biology or weapons.
EOF
cat > /tmp/lab/manual_lane.py <<'PY'
from pathlib import Path
import json,random,sys,os,time,re,shutil,traceback
from concurrent.futures import ThreadPoolExecutor
from api import chat
from author import deny
from pack import R,dg
M=R/'manual';sys.path.insert(0,str(M))
import importlib.util
# Load separate prior recipe modules with their own ROOT.
import package as pkg
pkg.ROOT=M
OLD=Path('/app/context/recipes/2-astra62-codex/forge');OLD2=Path('/app/context/recipes/1-fable-cc-context/from-earlier-pack/recipes/2-astra62-codex/forge')
def run(x,thinking):
 nm,idea=x;path=M/'raw'/(nm+'.txt')
 meta=R/'work'/(nm+'.info')
 if (R/'cand'/nm).exists() or meta.exists() and json.loads(meta.read_text()).get('fam')!='manual':return
 try:
  if not path.exists():
   t=time.time()
   raw,reason,u,_=chat([dict(role='system',content=(M/'cli_prompt_hard').read_text()),dict(role='user',content='Executable: /usr/local/bin/'+nm+'\nEngineering brief: '+idea)],'d',20000,.68,thinking,budget=4800)
   if reason!='stop' or len(raw)<1200:raise ValueError('incomplete')
   meta.write_text(json.dumps(dict(fam='manual',slug=nm,idea=idea,usage=u,thinking=thinking,seconds=time.time()-t)))
   path.write_text(raw)
  pkg.build(nm,data=path.read_text(),destination=R/'cand')
  output=R/'cand'/nm
  (R/'stats'/(nm+'.json')).write_text(json.dumps(dict(hash=dg(output),fam='manual',distinct=0)))
  print(time.strftime('%H:%M:%S'),'packed',nm,flush=True)
 except Exception as e:
  (M/'progress'/(nm+'.error')).write_text(traceback.format_exc()[-3500:])
  print('manual failed',nm,str(e)[-160:],flush=True)
def main():
 opts=[]
 for fn in ['brief1','brief2','briefrepo','briefops','briefdata','artifact-briefs','native-briefs']:
  for l in (OLD/fn).read_text().splitlines():
   if '|' not in l:continue
   k,*rest=l.split('|');v=rest[-1]
   if not deny.search(k+' '+v):opts.append((k,v))
 for l in (OLD2/'catalog').read_text().splitlines():
  if '|' not in l:continue
  x=l.split('|');k=x[0];v=x[-1]
  if not deny.search(k+' '+v):opts.append((k,v))
 rng=random.Random(121);rng.shuffle(opts);seen=set();clean=[]
 for k,v in opts:
  if k not in seen and re.fullmatch('[a-z0-9]+(?:-[a-z0-9]+)*',k):seen.add(k);clean.append((k,v))
 with ThreadPoolExecutor(58) as ex:
  fut=set();i=0
  while i<len(clean) and not (R/'MANUAL_STOP').exists():
   fut={f for f in fut if not f.done()}
   while i<len(clean) and len(fut)<58:
    x=clean[i];i+=1;fut.add(ex.submit(run,x,i%4!=0))
   time.sleep(2)
if __name__=='__main__':main()
PY
cd /tmp/lab && python3 -u manual_lane.py > logs/manual 2>&1