from pathlib import Path
import sys,ctypes as C,subprocess,tempfile,os,sqlite3,hashlib,json,time
D=Path(__file__).absolute().parent;sys.path.insert(0,str(D/'spec'))
from scan_profile import build
from scan_book import check
SEEDS=__SEEDS__
def main(capture=False,extra=False):
    with tempfile.TemporaryDirectory() as t:
        path=Path(t);lib=path/'lab.so';subprocess.run(['cc','-O2','-shared','-fPIC','-std=c99',str(D/'spec/readback.c'),'-o',str(lib)],check=True,timeout=30)
        w=C.c_int64;fn=C.CDLL(str(lib)).measurement;fn.argtypes=[C.POINTER(w),w]*3;fn.restype=w
        def read(x,q,c):
            a=[]
            for v in [x,q,c]:a+=[(w*len(v))(*v),len(v)]
            return int(fn(*a))
        seq=[6593003491456,17216004321,52869833368] if extra else SEEDS;seen=set();slow=0.
        for i,seed in enumerate(seq):
            with tempfile.TemporaryDirectory() as td:
                folder=Path(td);os.chown(folder,65534,65534);inp=folder/'readings.sqlite';out=folder/'calibration.sqlite'
                planted,values=build(str(inp),seed,1+i%4,read);inp.chmod(0o644);seen.add(tuple(values.values()))
                tick=time.monotonic();r=subprocess.run([sys.executable,'-B','/work/commission.py',str(inp),str(out)],cwd=td,user=65534,group=65534,extra_groups=(),capture_output=True,timeout=90,env={'LC_ALL':'C.UTF-8','PATH':'/usr/local/bin:/usr/bin:/bin','HOME':td,'PYTHONDONTWRITEBYTECODE':'1'});slow=max(slow,time.monotonic()-tick)
                if r.returncode or not out.is_file() or not check(inp,out,read):raise ValueError('calibration failed to replay for case '+str(i)+' '+repr(r.stderr[-350:]))
                if capture and i==0:
                    import shutil
                    shutil.copyfile(inp,'/capture/example.sqlite');shutil.copyfile(out,'/capture/example-calibration.sqlite')
        if capture:Path('/capture/summary.json').write_text(json.dumps(dict(distinct=len(seen),slowest=slow)))
    print('Every counter and pulse replay matched')
if __name__=='__main__':main()
