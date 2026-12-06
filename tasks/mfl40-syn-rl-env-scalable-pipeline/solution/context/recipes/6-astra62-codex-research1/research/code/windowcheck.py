"""Invoke a fresh SQLite host for one partitioned, ordered ROWS-frame report."""
import json,sys,resource,subprocess,os,hashlib
from pathlib import Path
def dump(x):return json.dumps(x,ensure_ascii=True,allow_nan=False,separators=(',',':'))
HOST="""import sys,sqlite3,json
rows=json.load(sys.stdin)
c=sqlite3.connect(':memory:');c.enable_load_extension(True);c.load_extension(sys.argv[1]);c.enable_load_extension(False)
c.execute('create table data(seq integer primary key,lane integer,a integer,b integer,c integer)')
q=int(sys.argv[2]);c.executemany('insert into data values (?,?,?,?,?)', ((i,i%q,*r) for i,r in enumerate(rows)))
def bound(i):return str(-i)+' preceding' if i<0 else 'current row' if not i else str(i)+' following'
frame='rows between '+bound(int(sys.argv[3]))+' and '+bound(int(sys.argv[4]))
sql='select frame_stat(a,b,c) over (partition by lane order by seq '+frame+') from data order by seq'
out=[x[0] for x in c.execute(sql)]
json.dump(out,sys.stdout,ensure_ascii=True,allow_nan=False,separators=(',',':'))
"""
def host(path,rows,part,lo,hi,cap=12,raw=False):
    def lim():
        resource.setrlimit(resource.RLIMIT_CPU,(cap,cap+1));resource.setrlimit(resource.RLIMIT_FSIZE,(10000000,10000000))
        if os.getuid()==0:os.setgroups([]);os.setgid(65534);os.setuid(65534)
    before=resource.getrusage(resource.RUSAGE_CHILDREN)
    z=subprocess.run([sys.executable,'-c',HOST,str(path),str(part),str(lo),str(hi)],input=dump(rows).encode(),capture_output=True,cwd='/tmp',env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1'},timeout=155,preexec_fn=lim)
    after=resource.getrusage(resource.RUSAGE_CHILDREN);cpu=after.ru_utime+after.ru_stime-before.ru_utime-before.ru_stime
    if raw:return z.returncode,cpu
    if z.returncode:raise ValueError('SQLite host exit '+str(z.returncode)+' '+z.stderr.decode(errors='replace')[-520:])
    vals=json.loads(z.stdout)
    if len(vals)!=len(rows) or any(type(x) not in (int,str) for x in vals):raise ValueError('wrong return type/length')
    return vals,cpu
def group(rows,part,i,lo,hi):
    a=rows[i%part::part];pos=i//part;l=max(0,pos+lo);r=min(len(a),pos+hi+1);return a[l:r] if l<r else []
def styles(i,n,big=False):
    if big:return [(1,-n//3,2),(3,-n//14,n//17)]
    return [(1,-2,1),(1,1,3),(2,-3,-1),(3,-11,5),(1,-n,n)]
def signature(y):return hashlib.sha256(dump(y).encode()).hexdigest()
