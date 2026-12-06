"""Supply a domain-specific field guide and complete released C translation unit with the native behavioral reference."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys,json,time,os,subprocess,tempfile,gzip,shutil,re,traceback,random
from pack import R,dg,write
from sample import read
from api import chat
from revise import rotate
D=R/'archive';F=R/'archive-guides';F.mkdir(exist_ok=True)
def guide(n):
 p=R/'cand'/n if (R/'cand'/n).is_dir() else R/'legacy_parents'/n;w=F/n;w.mkdir(exist_ok=True)
 try:
  src=(p/'solution/solve.sh').read_text();ticket=(p/'instruction.md').read_text();cases=(p/'tests/cases.py').read_text()
  docs='\n'.join(f.read_text(errors='replace')[:1800] for f in sorted((p/'environment/work').rglob('EXAMPLE.md')))
  pr="""Write the public field guide for a Python engineering team porting this actual local data utility. The user has the complete compiled C translation unit and a freely runnable native legacy binary as the exact specification; the guide must make the whole substantive domain problem and all important interfaces clear WITHOUT relying on inference from a few examples. Read the ACTUAL implementation shown, prioritize it over any conflicting existing prose. Describe its real CLI syntax (all supported subcommands, options, defaults, stdin, input/output paths), essential input grammar or binary layouts, output schema, core algorithms/stages and consequential edge/ordering/unit/state conventions. Describe actual behavior on supported records including meaningful edge choices without pretending compliance with an external standard the code only subsets. Where details genuinely require a large table or implementation-defined algorithm, name the exact public release behavior and scope. Do not copy source code, mention fixtures/private paths/solutions, burden users with provenance, or assign an old implementation task. Write a professional concise technical guide, 350-1000 words according to complexity. Refer to the command by bare name, not /usr/local/bin/NAME and no mention /work/portable.py or deployment implementation. Output ONLY JSON {"summary":"A task-specific 100–190 word description of the domain transformation, its concrete fields and three or four interdependent nontrivial operations, sensible in an engineering ticket. Plain paragraphs, without an implementation target or invented details.","guide":"Complete guide in Markdown with a meaningful title."}."""
  s,*_=chat([dict(role='system',content=pr),dict(role='user',content='Command: '+n+'\nLegacy implementation:\n'+src+'\nPrior documentation to check, not necessarily correct:\n'+ticket+'\nActual input and CLI usage, for corroboration:\n'+cases[:41000]+'\nPublic examples:\n'+docs)],'d',6900,.22,False,json_mode=True)
  j=json.loads(s);assert 200<len(j['summary'])<6000 and 650<len(j['guide'])<22000
  write(w/'guide.md',j['guide'].strip()+'\n');write(w/'summary',j['summary'].strip()+'\n');print(time.strftime('%H:%M:%S'),'guide',n,flush=True)
 except Exception as e:print('guide error',n,str(e)[:140],flush=True)
def csource(n):
 w=D/n;out=w/'released.c.gz'
 if out.exists():return
 if not (w/'legacy.py').is_file():return
 cmd=['docker','run','--rm','--read-only','--network','none','--memory','1g','--cpus','1','--tmpfs','/tmp:rw,size=128m','-e','PYTHONDONTWRITEBYTECODE=1','-v',str(w)+':/source:rw','lab-archive-compiler','bash','-c','set -eu\ncython -3 --embed -X binding=True,infer_types=False,embedsignature=False,emit_code_comments=False /source/legacy.py -o /tmp/legacy.c\ngzip -nc /tmp/legacy.c > /source/released.c.tmp.gz\nmv /source/released.c.tmp.gz /source/released.c.gz']
 q=subprocess.run(cmd,capture_output=True,timeout=70)
 if q.returncode:raise ValueError(q.stderr.decode(errors='replace')[-400:])
def update(n):
 dest=R/'cand'/(n+'-portable');f=R/'stats'/(n+'-portable.json');st=read(f)
 if not dest.is_dir() or st.get('archive_docs') or not st.get('hash'):return
 w=F/n
 if not (w/'summary').is_file() or not (w/'guide.md').is_file():return
 try:
  csource(n);released=D/n/'released.c.gz';assert released.is_file() and released.stat().st_size<1000000
  h=st['hash']
  if dg(dest)!=h:return
  with tempfile.TemporaryDirectory(dir=R/'tmp') as tmp:
   p=Path(tmp)/'enriched';shutil.copytree(dest,p)
   pub=p/'environment/work';shutil.copyfile(w/'guide.md',pub/'FIELD_GUIDE.md');shutil.copyfile(released,pub/'archive/released.c.gz')
   text=(p/'instruction.md').read_text();k=text.index('\n\n');intro=text[:k]+'\n\n'+(w/'summary').read_text().strip()+'\n\n**/work/FIELD_GUIDE.md** documents the domain, CLI, formats and operation of the released utility. The complete generated C translation unit for the shipped executable is available at **/work/archive/released.c.gz** (read it with `gzip -dc /work/archive/released.c.gz`). Both the implementation and the offline executable are available to settle any compatibility choice.\n'
   text=intro+text[k:]
   text=text.replace('The supported workload consists of local, deterministic file and standard-input transactions of the kinds illustrated by this utility, including different valid field contents, record orders, quantities, and combinations of its commands.', 'Support the local deterministic commands of the archived utility with relative input and output filenames, their valid file formats and combinations of commands in a single working directory. The examples are illustrative, not an exhaustive list of its subcommands or inputs.')
   write(p/'instruction.md',text)
   assert sum(x.stat().st_size for x in p.rglob('*') if x.is_file())<4850000
   if not rotate(dest,p,h):return
  nh=dg(dest);st.update(hash=nh,prior=h,archive_docs=True,rev='complete-release-and-field-guide');write(f,json.dumps(st))
  v=read(R/'probe'/f.name)
  if v.get('hash')==h:v.update(hash=nh,carried_from=h);write(R/'probe'/f.name,json.dumps(v))
  print(time.strftime('%H:%M:%S'),'released complete source and guide',n,flush=True)
 except Exception as e:print('guide attach error',n,str(e)[:170],flush=True)
def main():
 seen=set();pending={};done=set();rng=random.Random(164)
 with ThreadPoolExecutor(44) as ex,ThreadPoolExecutor(4) as cx:
  while not (R/'GUIDE_STOP').exists():
   pending={k:f for k,f in pending.items() if not f.done()};opts=[]
   for f in (R/'stats').glob('*.json'):
    st=read(f);n=f.stem
    if st.get('fam')!='manual' or not (R/'cand'/n).is_dir():continue
    if n not in seen and not (F/n/'summary').exists():opts.append((rng.random(),n))
    if (R/'cand'/(n+'-portable')).is_dir() and (F/n/'summary').is_file() and n not in done:done.add(n);cx.submit(update,n)
   for p in (R/'legacy_parents').glob('*'):
    n=p.name
    if n not in seen and not (F/n/'summary').exists():opts.append((rng.random(),n))
    if (R/'cand'/(n+'-portable')).is_dir() and (F/n/'summary').is_file() and n not in done:done.add(n);cx.submit(update,n)
   opts.sort()
   for _,n in opts[:max(0,44-len(pending))]:seen.add(n);pending[n]=ex.submit(guide,n)
   time.sleep(3)
if __name__=='__main__':main()
