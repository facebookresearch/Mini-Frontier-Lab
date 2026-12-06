cat > publish.py <<'PY'
"""Publish a complete checked tree with a same-filesystem atomic directory exchange."""
from pathlib import Path
from pack import R,dg
import ctypes,ctypes.util,errno,os,time,shutil,tempfile,json
libc=ctypes.CDLL(None,use_errno=True)
exchange=libc.renameat2
exchange.argtypes=[ctypes.c_int,ctypes.c_char_p,ctypes.c_int,ctypes.c_char_p,ctypes.c_uint]
exchange.restype=ctypes.c_int
def swap(a,b):
 if exchange(-100,os.fsencode(a),-100,os.fsencode(b),2):
  no=ctypes.get_errno();raise OSError(no,os.strerror(no))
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
  swap(tmp,out)
  stamp=time.strftime('%Y%m%d-%H%M%S',time.gmtime());q=R/'release-history';q.mkdir(exist_ok=True)
  (q/(stamp+'.json')).write_text(json.dumps(wanted,sort_keys=True))
  print(time.strftime('%H:%M:%S'),'atomically delivered',len(wanted),'updated',len(updates),'departed',len(set(old)-set(wanted)),flush=True)
 finally:shutil.rmtree(tmp,ignore_errors=True)
PY
python3 - <<'PY'
from pathlib import Path
p=Path('curate.py');s=p.read_text();a=s.index(' old={');b=s.index("if __name__==",a);s=s[:a]+''' from publish import publish
 publish(rows,out)
'''+s[b:];p.write_text(s)
PY
python3 - <<'PY'
from publish import swap
from tempfile import TemporaryDirectory
from pathlib import Path
with TemporaryDirectory(dir='/tmp/lab/tmp') as t:
 a=Path(t)/'a';b=Path(t)/'b';a.mkdir();b.mkdir();(a/'proof').write_text('A');(b/'proof').write_text('B');swap(a,b);assert (a/'proof').read_text()=='B' and (b/'proof').read_text()=='A'
print('same-filesystem directory exchange passed')
PY
python3 -u resume_lanes.py curate