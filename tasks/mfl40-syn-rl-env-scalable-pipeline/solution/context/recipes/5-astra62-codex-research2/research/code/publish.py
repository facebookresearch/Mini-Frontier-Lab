"""Publish a complete checked tree with a same-filesystem atomic directory exchange."""
from pathlib import Path
from pack import R,dg
import ctypes,ctypes.util,errno,os,time,shutil,tempfile,json,signal
libc=ctypes.CDLL(None,use_errno=True)
exchange=libc.renameat2
exchange.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
exchange.restype=ctypes.c_int
def swap(a,b):
 if exchange(-100,os.fsencode(a),-100,os.fsencode(b),2):
  no=ctypes.get_errno();raise OSError(no,os.strerror(no))
def commit(a,b):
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
def rotate(stage,out,wanted,old,updates):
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
def publish(rows,out):
 wanted={r[1]:r[2] for r in rows};old={p.name:p for p in out.iterdir() if p.is_dir()};updates={}
 if len(wanted)<min(len(old),400):print('declined smaller portfolio',len(wanted),flush=True);return
 for _,n,h,p in rows:
  if n not in old or dg(old[n])!=h:updates[n]=p
 if not updates and set(old)==set(wanted):return
 tmp=Path(tempfile.mkdtemp(prefix='release-',dir=R/'tmp'))
 try:
  for _,n,h,p in rows:
   if n in updates:
    dest=tmp/n;shutil.copytree(p,dest)
    if dg(dest)!=h:print('source changed during snapshot:',n,flush=True);return
   else:shutil.copytree(old[n],tmp/n,copy_function=os.link)
  if len(wanted)!=len(list(tmp.iterdir())):raise RuntimeError('incomplete stage')
  try:method=commit(tmp,out)
  except OSError as e:
   if e.errno!=errno.EXDEV:raise
   method=rotate(tmp,out,wanted,old,updates)
  stamp=time.strftime('%Y%m%d-%H%M%S',time.gmtime());q=R/'release-history';q.mkdir(exist_ok=True)
  (q/(stamp+'.json')).write_text(json.dumps(wanted,sort_keys=True))
  print(time.strftime('%H:%M:%S'),'published whole tree',method,len(wanted),'updated',len(updates),'departed',len(set(old)-set(wanted)),flush=True)
 finally:shutil.rmtree(tmp,ignore_errors=True)
