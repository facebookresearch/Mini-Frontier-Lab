python3 - <<'PY'
from pathlib import Path
p=Path('archive_lane.py');s=p.read_text().replace("core=p.name;n=core+'-portable'", "core=p.name;n=core+'-portable'").replace("write(R/'work'/(n+'.info'),json.dumps(dict(fam='archive',slug=n,core=core,idea=idea)))", """group=core[7:] if st.get('source_method')=='split-authored' and core.startswith('legacy-') else core
   write(R/'work'/(n+'.info'),json.dumps(dict(fam='archive',slug=n,core=group,idea=idea)))""").replace("fam='archive',core=core,parent=st['hash']", "fam='archive',core=group,parent=st['hash'],source_method=st.get('source_method','full-ticket')")
s=s.replace("opts.sort()\n   for _,n,p,st in opts", """for p in (R/'legacy_parents').glob('*'):
    n=p.name
    if n in pending or n in seen or (R/'cand'/(n+'-portable')).exists() or not p.is_dir():continue
    meth=(R/'legacy_write'/n/'method').read_text().strip()
    opts.append((rng.random()+.05,n,p,{'hash':dg(p),'source_method':meth}))
   opts.sort()
   for _,n,p,st in opts""").replace('ThreadPoolExecutor(6)','ThreadPoolExecutor(8)').replace('max(0,6-len(pending))','max(0,8-len(pending))');p.write_text(s)
p=Path('archive_docs.py');s=p.read_text().replace("p=R/'cand'/n;w=F/n", "p=R/'cand'/n if (R/'cand'/n).is_dir() else R/'legacy_parents'/n;w=F/n").replace("opts.sort()\n   for _,n in opts", """for p in (R/'legacy_parents').glob('*'):
    n=p.name
    if n not in seen and not (F/n/'summary').exists():opts.append((rng.random(),n))
    if (R/'cand'/(n+'-portable')).is_dir() and (F/n/'summary').is_file() and n not in done:done.add(n);cx.submit(update,n)
   opts.sort()
   for _,n in opts""");p.write_text(s)
p=Path('archive_verify.tpl');s=p.read_text().replace("PYTHON,'-ISB'","PYTHON,'-SB'").replace("'PYTHONHASHSEED':'0'","'PYTHONHASHSEED':'0','PYTHONSAFEPATH':'1'");p.write_text(s)
p=Path('metrics.py');s=p.read_text().replace("'bridge','synth'","'bridge','synth','archive','archive-draft','releng'");p.write_text(s)
PY
touch FIELD_STOP
true
ps -C python3 -o pid=,args= | awk '$2=="python3" && $4=="archive_docs.py" {print $1}' | xargs -r kill
python3 -m py_compile archive_lane.py archive_docs.py
