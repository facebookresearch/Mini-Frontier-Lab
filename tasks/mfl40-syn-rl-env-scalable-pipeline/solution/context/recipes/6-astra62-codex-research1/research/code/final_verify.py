"""Certify live bytes and Unix modes against the independent official checker records."""
from live import *
from evidence import E,write,ss
from confirmpair import union,firm
from artifactmap import issues,extrarole
from lintpublic import flags
from sensitive_style import bad as debate
from audit import footer
import datetime,tomllib,re
def verification(final=False):
   timeword=datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')
   snap=read(R/'selection/manifest.json',{});sl={u['s']:u for u in snap.get('rows',[])}
   allp=sorted(D.iterdir());assert 1<=len(allp)<=400 and all(p.is_dir() and not p.is_symlink() for p in allp)
   assert {p.name for p in allp}==set(sl),'publisher and destination differ'
   out=[];dirs=['adm','ready-admit','derive-admit','seal-admit','up-admit','clarify-admit','edit-admit','typed-admit','binding-admit','sem-admit','fproof-admit','card-admit','plaincard-admit','doc-admit','sedfast-admit','nrepair-admit']
   bases={l.split()[0] for l in Path('/app/substrate/bases.txt').read_text().splitlines()};hh=set()
   for p in allp:
     s=p.name;dg=digest(p);row=sl[s];assert dg==row['dg'];assert dg not in hh;hh.add(dg)
     counts=list(p.rglob('*'));assert not any(f.is_symlink() for f in counts)
     files=[f for f in counts if f.is_file()];sz=sum(f.stat().st_size for f in files);assert sz<=5_000_000 and len(files)<=200
     t=tomllib.loads((p/'task.toml').read_text());env=t['environment'];assert t['agent']['timeout_sec']<=14400 and t['verifier']['timeout_sec']<=14400 and env['cpus']<=4 and env['memory_mb']<=16384 and env.get('gpus',0)==0
     fr=re.findall(r'^\s*FROM\s+(\S+)',(p/'environment/Dockerfile').read_text(),re.M|re.I);assert len(fr)==1 and fr[0] in bases
     instr=(p/'instruction.md').read_text();assert read(R/'critique-rulings'/s/(dg+'.json'),{}).get('status')!='DROP',s;assert not (debate(instr) or flags(instr) or issues(p,method(s),footer(method(s),s)) or extrarole(instr)),s
     records=[]
     for d in dirs:
      receipt=read(R/d/(s+'.json'),{})
      if not (receipt.get('ok') and receipt.get('dg')==dg):continue
      st=Path(receipt['path']);actual=read(st/'check_results'/s/'task.json',{})
      if not (actual.get('admitted') and actual.get('cleanup_ok') and not actual.get('infra_error') and actual.get('oracle')==[1,1] and actual.get('nop')==[0,0] and actual.get('regrade')==[1] and not actual.get('probe_pass') and actual.get('probes',{}).get('touch')==0):continue
      if digest(st/'tasks'/s)!=dg:continue
      records.append((d,actual.get('task_sha256','')))
     assert records,'no actual path and byte-matching official checker result for '+s
     out.append(dict(slug=s,hash=dg,official_task_hash=records[0][1],route=row['source'],spec_review=int(row['final']),admissions=','.join(d for d,h in records),files=len(files),bytes=sz,base=fr[0]))
   pairs=[(v['a'],v['b']) for v in union() if firm(v) and v['a'] in sl and v['b'] in sl];assert not pairs,pairs
   lineage=collections.Counter((R/'lineages'/s).read_text().strip() if (R/'lineages'/s).exists() else s for s in sl);assert max(lineage.values())<=1
   z=subprocess.run(['python3','/opt/rsi/check_submission.py'],capture_output=True,text=True);assert z.returncode==0,z.stdout[-2200:];fmt=json.loads(z.stdout.strip().splitlines()[-1]);assert fmt['format_ok']==len(out) and not fmt['ignored_beyond_cap']
   oc=collections.Counter(ss.classify(x) for f in (R/'outcomes').glob('*.json') if (x:=read(f,{})).get('slug') in sl and x.get('dg')==sl[x['slug']]['dg'])
   write('delivery-admission-ledger',out,['slug','hash','official_task_hash','admissions','spec_review','route','files','bytes','base'])
   txt=f"{timeword}: the format checker accepted {fmt['format_ok']} of {fmt['folders']} folders, with none beyond the cap. For each of the {len(out)} folders I recomputed a hash of every relative filename, file mode and file byte and matched the same contents at the official checker’s build path. Every reference passed twice, both untouched starts scored zero, solved regrading scored one, and touching the named paths scored zero. Largest folder: {max(x['bytes'] for x in out):,} bytes; most files in a folder: {max(x['files'] for x in out)}. Environment and timeout limits passed. No selected pair violated a confirmed duplicate or parent/child exclusion. These screens do not prove the hidden judge will consider every pair distinct. Exact delivered-version Qwen receipts at this check: {oc['S']} solved, {oc['F']} finished wrong/step-capped, {oc['U']} other endings. Unfinished attempts are not graded by this report."
   dest=E.parent/('FINAL_CHECK.md' if final else 'CHECKPOINT_CHECK.md');dest.write_text(txt+'\n')
   print(txt)
if __name__=='__main__':verification('--final' in sys.argv)
