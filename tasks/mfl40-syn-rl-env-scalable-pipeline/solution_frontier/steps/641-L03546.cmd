python3 - <<'PY'
from pathlib import Path
p=Path('publish.py');s=p.read_text();i=s.index('def publish(');s=s[:i]+'''def rotate(stage,out,wanted,old,updates):
 # Some shiftfs lower-layer top directories cannot be renamed (EXDEV). All task child directories are ours.
 backup=Path(tempfile.mkdtemp(prefix='previous-dirs-',dir=R/'tmp'));moves=[]
 def mv(a,b):os.rename(a,b);moves.append((a,b))
 sig=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGINT,signal.SIGTERM,signal.SIGHUP})
 try:
  removed=sorted(set(old)-set(wanted));added=sorted(set(wanted)-set(old))
  for n in sorted(set(updates)&set(old)):
   mv(out/n,backup/n);mv(stage/n,out/n)
  for i in range(max(len(removed),len(added))):
   if i<len(removed):mv(out/removed[i],backup/removed[i])
   if i<len(added):mv(stage/added[i],out/added[i])
 except BaseException:
  for a,b in reversed(moves):os.rename(b,a)
  raise
 finally:signal.pthread_sigmask(signal.SIG_SETMASK,sig)
 shutil.rmtree(backup);return 'staged-entry-renames'
'''+s[i:];s=s.replace('  method=commit(tmp,out)','''  try:method=commit(tmp,out)
  except OSError as e:
   if e.errno!=errno.EXDEV:raise
   method=rotate(tmp,out,wanted,old,updates)''');p.write_text(s)
PY
python3 -u resume_lanes.py curate