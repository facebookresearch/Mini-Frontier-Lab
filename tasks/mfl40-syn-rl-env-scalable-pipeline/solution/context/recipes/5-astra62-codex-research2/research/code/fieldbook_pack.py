"""Write a field guide from replayed public transactions, exact CLI declarations and searchable native source anchors."""
from pathlib import Path
import re,os,json,sys,subprocess,shutil,tempfile,time,hashlib,gzip,random,ast,shlex
from concurrent.futures import ThreadPoolExecutor
from pack import R,write,dg
from sample import read
from select_rules import qverdict
D=R/'fieldbook';D.mkdir(exist_ok=True)
def guide(p,book):
 pub=p/'environment/work';py=(p/'solution/portable.py').read_text();tree=ast.parse(py);c=gzip.open(pub/'archive/released.c.gz','rt').read().splitlines()
 tool=Path(book['records'][0]['tool']).name;parts=['# '+tool+' release field guide','The following sessions were recorded by executing the archived program. Open /work/fieldbook/records.json for the complete initial files and standard input. Each file is labelled utf8 or base64. Session numbers start at 1. Reproduce any session from a clean temporary directory with:\n\n```sh\npython3 /work/fieldbook/replay.py /work/fieldbook/records.json 1\n```','## Observed transactions']
 for i,x in enumerate(book['records'],1):
  parts.append(f"**Session {i}** ({x['change']}; based on {x['source']}).")
  for s,o in zip(x['calls'],x['observed']):
   cmd=shlex.join([tool,*s['args']]);msg='exit '+str(o['exit'])
   if o['changed']:msg+='; wrote or changed '+', '.join('`'+k+'`' for k in o['changed'])
   if o['removed']:msg+='; removed '+', '.join('`'+k+'`' for k in o['removed'])
   z=o['stdout']
   if z.get('utf8',''):msg+='; stdout begins '+repr(z['utf8'][:100])
   elif z.get('bytes'):msg+='; stdout '+str(z['bytes'])+' bytes'
   parts.append('- `'+cmd+'`: '+msg+'.')
 decl=[]
 for v in ast.walk(tree):
  if isinstance(v,ast.Call) and isinstance(v.func,ast.Attribute) and v.func.attr in ['add_argument','add_parser','add_subparsers','add_mutually_exclusive_group'] and v.args:
   d=ast.unparse(v);decl.append((v.lineno,d))
 if decl:
  parts+=['## Parser declarations','These declarations from the released program identify argument spelling, flags, and parser-specific defaults. A declaration on a subparser applies in that subparser.\n\n```python\n'+'\n'.join(v for _,v in sorted(decl)[:130])+'\n```']
 names={v.name for v in ast.walk(tree) if isinstance(v,(ast.FunctionDef,ast.AsyncFunctionDef)) and len(v.name)>2 and v.name not in ('__init__','__repr__','__str__')}
 pat=re.compile(r'\b(__pyx_pf_\w+)\s*\(');matches={}
 for i,l in enumerate(c,1):
  if not l.lstrip().startswith('static ') or '{' not in l:continue
  m=pat.search(l)
  if not m:continue
  s=m[1]
  for n in sorted(names,key=len,reverse=True):
   if s.endswith(n) and (len(s)==len(n) or s[-len(n)-1] in '0123456789_'):
    matches.setdefault(n,(s,i));break
 if matches:
  tab=['| Operation name | Line in decompressed C | Function symbol |','|---|---:|---|']
  for n,(symbol,ln) in sorted(matches.items(),key=lambda x:x[1][1])[:90]:tab.append(f'| `{n}` | {ln} | `{symbol}` |')
  parts+=['## Navigating the release','These literal procedure names and line numbers refer to definitions in the complete shipped C translation unit. For example, use `gzip -dc /work/archive/released.c.gz | less` if a pager is available, or inspect the indicated lines with sed.\n\n'+'\n'.join(tab)]
 assert len(decl)+len(matches)>=3
 return '\n\n'.join(parts)+'\n',len(matches),len(decl)
def build(n,st):
 p=R/'cand'/n;nm=n.removesuffix('-portable')+'-release-fieldbook';dest=R/'cand'/nm;w=D/n;w.mkdir(exist_ok=True);h=st['hash']
 try:
  pub=p/'environment/work'
  run=subprocess.run(['docker','run','--rm','--read-only','--network','none','--memory','1g','--cpus','1','--pids-limit','85','--tmpfs','/tmp:rw,exec,size=140m','-v',str(pub)+':/work:ro','-v',str(R/'fieldbook_observe.py')+':/record.py:ro','python:3.12-slim-bookworm','python3','-B','/record.py','--collect'],capture_output=True,timeout=80)
  assert run.returncode==0,run.stderr.decode(errors='replace')[-320:];book=json.loads(run.stdout);doc,names,dc=guide(p,book)
  if dg(p)!=h:return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   d=Path(td)/'ed';shutil.copytree(p,d);pub=d/'environment/work';write(pub/'FIELD_GUIDE.md',doc);write(pub/'fieldbook/records.json',json.dumps(book,ensure_ascii=True,indent=1)+'\n');shutil.copyfile(R/'fieldbook_observe.py',pub/'fieldbook/replay.py')
   # Field book itself only needs the replayer. Strip collection-only methods.
   replayer=(pub/'fieldbook/replay.py').read_text();replayer=replayer[:replayer.index('def extract(doc):')]+replayer[replayer.index('def replay(args):'):replayer.index("if __name__=='__main__':")]+"if __name__=='__main__':replay(sys.argv[1:])\n";write(pub/'fieldbook/replay.py',replayer)
   original=(p/'instruction.md').read_text();k=re.search(r'(?m)^The [^\n]*? data utility is available as a native Linux executable',original);assert k
   ex=book['records'][0];ops=[shlex.join([Path(ex['tool']).name,*s['args']]) for s in ex['calls']];cmd=' then '.join('`'+o+'`' for o in ops)
   intro=original.split('\n\n',1)[0]+'\n\nPort the complete released command to the deployment worker described below. One operational sequence is '+cmd+'. The accompanying **/work/FIELD_GUIDE.md** is a field log, with inputs, outputs and controlled changes for this utility. It includes a navigation index for the release. Its complete generated C translation unit is **/work/archive/released.c.gz** and its native executable can be run locally. Together these expose the processing rules for the full command.\n\n'
   write(d/'instruction.md',intro+original[k.start():])
   # Replay the new public sessions in the same strict native/Python comparator, too.
   test=d/'tests';fresh=[dict(files=x['files'],steps=[dict(args=v['args'],stdin=v['stdin']) for v in x['calls']]) for x in book['records'] if x['change']!='original public example']
   write(test/'field-records.json',json.dumps(fresh));py=(test/'verify.py').read_text();s='fs=list(cases());';assert s in py
   helper="""def field_cases():
    import base64
    def dec(v):return v['utf8'].encode() if 'utf8' in v else base64.b64decode(v['base64'])
    for f in json.loads((D/'field-records.json').read_text()):
        yield {'files':{k:dec(v) for k,v in f['files'].items()},'steps':[{'args':s['args'],'stdin':dec(s['stdin'])} for s in f['steps']]}
"""
   py=py.replace('def main(capture=False):',helper+'\ndef main(capture=False):').replace(s,'fs=list(cases())+list(field_cases());');assert 'def field_cases()' in py;write(test/'verify.py',py)
   probe=subprocess.run(['docker','run','--rm','--network','none','--cpus','1','--memory','1g','--pids-limit','80','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','python:3.12-slim-bookworm','python3','-B','/work/fieldbook/replay.py','/work/fieldbook/records.json'],capture_output=True,timeout=85);assert probe.returncode==0,probe.stderr[-200:]
   assert sum(f.stat().st_size for f in d.rglob('*') if f.is_file())<4650000;os.rename(d,dest)
  nh=dg(dest);st2={**st,'fam':'fieldbook','core':st.get('core',n),'hash':nh,'fieldbook':True,'parent_task':n,'prior':h,'changed_records':book['distinct_changes'],'source_anchors':names,'cli_declarations':dc}
  write(R/'stats'/(nm+'.json'),json.dumps(st2));write(R/'work'/(nm+'.info'),json.dumps(dict(fam='fieldbook',core=st2['core'],idea=read(R/'work'/(n+'.info')).get('idea',n))))
  write(R/'probe'/(nm+'.json'),json.dumps(dict(hash=nh,ok=True,n=len(fresh),kind='public-release controlled file changes with different successful outputs, all published transactions replayed as ordinary user')))
  write(w/'ok.json',json.dumps(st2));print(time.strftime('%H:%M:%S'),'grounded fieldbook',n,len(fresh),names,dc,flush=True)
 except Exception as e:write(w/('err-'+h),str(e)[-550:]);print('book withheld',n,str(e)[-140:],flush=True)
def main():
 seen=set();pd={};rng=random.Random(969)
 with ThreadPoolExecutor(7) as ex:
  while not (R/'FIELDBOOK_STOP').exists():
   pd={n:f for n,f in pd.items() if not f.done()};a=[]
   for q in (R/'stats').glob('*.json'):
    n=q.stem;st=read(q);h=st.get('hash')
    if st.get('fam')!='archive' or not st.get('archive_docs') or n in pd or (n,h) in seen or (D/n/'ok.json').exists() or (D/n/('err-'+str(h))).exists() or getneg('demorun',n,h):continue
    baseline=qverdict(n,h)[0];ad=read(R/'adm'/q.name)
    if not ad.get('ok') or ad.get('hash')!=h:continue
    if baseline is not False and int(hashlib.sha256(n.encode()).hexdigest()[:4],16)%4:continue
    a.append((4*(baseline is False)+1.1*bool(st.get('extended'))+rng.random(),n,st))
   for _,n,st in sorted(a,reverse=True)[:max(0,7-len(pd))]:seen.add((n,st['hash']));pd[n]=ex.submit(build,n,st)
   time.sleep(5)
def getneg(dr,n,h):
 x=read(R/dr/(n+'.json'));return x.get('hash')==h and x.get('ok') is False
if __name__=='__main__':main()
