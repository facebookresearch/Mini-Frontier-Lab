python3 - <<'PY'
from pathlib import Path
p=Path('publish.py');s=p.read_text().replace('import ctypes,ctypes.util,errno,os,time,shutil,tempfile,json','import ctypes,ctypes.util,errno,os,time,shutil,tempfile,json,signal');a=s.index('def publish(');s=s[:a]+'''def commit(a,b):
 try:swap(a,b);return 'exchange'
 except OSError as e:
  # shiftfs rejects the exchange flag for populated targets. Stage completely before either ordinary rename.
  if e.errno not in (errno.EINVAL,errno.ENOSYS,errno.ENOTEMPTY,errno.EEXIST,errno.EOPNOTSUPP):raise
 backup=a.with_name(a.name+'.previous')
 sig=signal.pthread_sigmask(signal.SIG_BLOCK,{signal.SIGINT,signal.SIGTERM,signal.SIGHUP})
 try:
  os.rename(b,backup)
  try:os.rename(a,b)
  except BaseException:
   os.rename(backup,b);raise
 finally:signal.pthread_sigmask(signal.SIG_SETMASK,sig)
 shutil.rmtree(backup,ignore_errors=True);return 'two-renames'
'''+s[a:];s=s.replace('  swap(tmp,out)','  method=commit(tmp,out)').replace("'atomically delivered',len(wanted)","'published whole tree',method,len(wanted)");p.write_text(s)
PY
python3 - <<'PY'
from publish import commit
from tempfile import TemporaryDirectory
from pathlib import Path
with TemporaryDirectory(dir='/tmp/lab/tmp') as t:
 a=Path(t)/'a';b=Path(t)/'b';a.mkdir();b.mkdir();(a/'proof').write_text('A');(b/'proof').write_text('B');m=commit(a,b);assert (b/'proof').read_text()=='A'
print('directory publication proof:',m)
PY
python3 -u resume_lanes.py curate