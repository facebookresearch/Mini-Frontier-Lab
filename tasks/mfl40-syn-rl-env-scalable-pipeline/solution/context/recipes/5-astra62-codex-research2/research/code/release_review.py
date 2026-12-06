"""Evidence-first archive review: actual public demos, normative source and comparator, then independent guide audit."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import time,json,os,re,random,subprocess,tempfile,hashlib,shutil,sys
from pack import R,write,dg
from sample import read
from api import chat
from audit import getjson
D=R/'portqa';E=R/'demorun';D.mkdir(exist_ok=True);E.mkdir(exist_ok=True)
def demo(n,p,st):
 h=st['hash'];pub=p/'environment/work';fam=st['fam'];key=hashlib.sha256((dg(pub)+(p/'solution/solve.sh').read_text()+(R/'demo_inside.py').read_text()).encode()).hexdigest()
 c=E/'cache'/(key+'.json')
 if c.is_file():out=read(c)
 else:
  with tempfile.TemporaryDirectory(dir=R/'tmp') as td:
   tmp=Path(td);cmd=['docker','run','--rm','--read-only','--network','none','--tmpfs','/tmp:rw,exec,size=192m','--cpus','1','--memory','1g','--pids-limit','96','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(pub)+':/work:ro','-v',str(R/'demo_inside.py')+':/run-demos.py:ro']
   if fam=='manual':
    sh=(p/'solution/solve.sh').read_text();src=sh.split("<<'RSI_PROGRAM_EOF'\n")[1].split('\nRSI_PROGRAM_EOF')[0]+'\n';write(tmp/'tool',src,0o755);cmd+=['-v',str(tmp/'tool')+':/usr/local/bin/'+n+':ro']
   cmd+=['python:3.12-slim-bookworm','python3','-B','/run-demos.py']
   r=subprocess.run(cmd,capture_output=True,timeout=105)
   if r.returncode:raise ValueError(r.stderr.decode(errors='replace')[-400:])
   cards=json.loads(r.stdout);assert cards
   out=dict(ok=not any(x.get('issues') for x in cards),cases=cards,commands=sum(x.get('commands',0) for x in cards),observables=sum(x.get('observables',0) for x in cards));write(c,json.dumps(out))
 if dg(p)==h:write(E/(n+'.json'),json.dumps(dict(hash=h,revision=2,**out)))
def material(p):
 pub=p/'environment/work';source=p/'solution/portable.py';refs=[p/'instruction.md',pub/'FIELD_GUIDE.md',pub/'RELEASE.md',source,pub/'start.py',pub/'comparison.py',p/'tests/verify.py']
 fn=lambda q:q.relative_to(p).as_posix()+':\n'+q.read_text(errors='replace')
 a=[fn(x) for x in refs if x.is_file()]
 more=[*sorted(pub.rglob('EXAMPLE.md')),*sorted((p/'tests').glob('*cases.py'))]
 cap=max(1000,73000//max(1,len(more)))
 a+= [fn(x)[:cap]+ ('\n[preview truncated; absence in preview is not evidence]' if x.stat().st_size>cap else '') for x in more]
 return '\n\n'.join(a)
def audit(n,p,st):
 h=st['hash'];rec=read(E/(n+'.json'));k=D/(n+'.json')
 if rec.get('hash')!=h:return
 pub=p/'environment/work';exe=[f for f in (pub/'archive').iterdir() if f.is_file() and f.name!='released.c.gz'][0]
 ident=exe.read_bytes()==(p/'tests/archive.native').read_bytes()
 if not ident:write(k,json.dumps(dict(hash=h,ok=False,issues=[{'kind':'verifier','where':'public native versus tests/archive.native','reason':'different byte sequences'}],hard=3)));return
 guide=(pub/'FIELD_GUIDE.md').is_file() or (pub/'RELEASE.md').is_file()
 e={'checked_public_binary_equals_verifier_binary':ident,'measured_public_demos':rec,'differential_run':read(R/'probe'/(n+'.json'))}
 msg=("Check the worker-facing engineering ticket and field guide against the ACTUAL code. Both public release C and directly runnable native executable are normatively available if listed. The destination program is a port; requiring equivalent observable behavior to this public release is well-defined. However a concrete incorrect word, command name, flag, layout, unit, ordering, default, error treatment or interpretation in the instructions or its referenced guide is a specification defect even in the presence of an oracle. Pay particular attention to the 100-190 word domain summary under the title and the field guide. Verify actual argument order, selection of subcommands, meaningful boundary choices, file names and invocation behavior. Compare actual code and evidence, do not infer claims from missing excerpts; do not object to implementation details only in the normative source. The compiled binary is generated from the Python reference; private test records select actual supported workflows, not prescribed outputs. One reader re-executed public demos explicitly, with results supplied. If asserting an error, quote a precise worker-facing phrase and specify the contradictory code, why it matters to a worker, and a literal correction. Do not write an essay or repeat data. Output json {\"ok\": true/false,\"issues\":[{\"kind\":\"prose|reference|verifier\",\"where\":\"quote and function\",\"reason\":\"counterexample\",\"correction\":\"precise edit\"}],\"hard\":1..5,\"checked\":\"one clause with concrete evidence\"}; at most five issues. No issues in an accepted task.")
 try:
  msg2='Execution evidence:\n'+json.dumps(e)+'\nPublic interface, complete original high-level implementation of the native release and actual verifier:\n'+material(p)
  s,*_=chat([dict(role='system',content=msg),dict(role='user',content=msg2)],'d',2300,.1,False,json_mode=True)
  j=getjson(s);assert type(j.get('ok'))==bool and isinstance(j.get('issues'),list) and type(j.get('hard'))==int
  if not rec.get('ok'):j['issues'].append(dict(kind='prose',where='documented public invocation replay',reason=json.dumps([x for x in rec['cases'] if x.get('issues')])[:1050]))
  j['ok']=bool(j['ok'] and not j['issues']);j.update(hash=h,guide=guide,check='field guide versus executable source plus replayed public demos')
  if dg(p)!=h:return
  write(k,json.dumps(j));print(time.strftime('%H:%M:%S'),'release review',n,j['ok'],str(j.get('issues'))[:160],flush=True)
 except Exception as e:print('release audit error',n,str(e)[-140:],flush=True)
def main():
 pend={};qq={};tries={};rng=random.Random(834)
 with ThreadPoolExecutor(8) as dx,ThreadPoolExecutor(43) as ax:
  while not (R/'PORTREVIEW_STOP').exists():
   pend={n:f for n,f in pend.items() if not f.done()};qq={n:f for n,f in qq.items() if not f.done()};a=[];b=[]
   for f in (R/'stats').glob('*.json'):
    n=f.stem;st=read(f);h=st.get('hash');fm=st.get('fam');p=R/'cand'/n
    if fm not in ('manual','archive','repo') or not p.is_dir() or not h:continue
    bench=read(E/f.name);v=rng.random()+1.3*(Path('/app/output/tasks')/n).is_dir()+.8*bool(st.get('archive_docs'))+.4*bool(st.get('extended'))
    if bench.get('hash')!=h or bench.get('ok') is False and bench.get('revision')!=2:
     if n not in pend and tries.get((n,h,'demo'),0)<2:a.append((v,n,p,st))
    elif fm in ('archive','repo') and (st.get('archive_docs') or int(h[:2],16)<15) and n not in qq and read(D/f.name).get('hash')!=h and tries.get((n,h,'qa'),0)<2:b.append((v,n,p,st))
   for arr,exe,func,reg,tag,num in [(a,dx,demo,pend,'demo',8),(b,ax,audit,qq,'qa',43)]:
    for _,n,p,st in sorted(arr,reverse=True)[:max(0,num-len(reg))]:
     key=n,st['hash'],tag;tries[key]=tries.get(key,0)+1;reg[n]=exe.submit(func,n,p,st)
   time.sleep(3)
if __name__=='__main__':main()
