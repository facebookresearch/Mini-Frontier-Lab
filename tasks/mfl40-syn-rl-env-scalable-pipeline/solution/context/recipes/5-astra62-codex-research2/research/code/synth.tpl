"""Generate feasible measurement records with the original native routine; replay the submitted settings."""
from pathlib import Path
import json,sys,time,subprocess,tempfile,os,random
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import profiles
# Load an unmodified measuring routine from the pristine C source.
import ctypes as ct
SEEDS=__SEEDS__
STAGES=__STAGES__
def vals(seq,lo=-(1<<40),hi=1<<40,maxlen=1024):
    return isinstance(seq,list) and len(seq)<=maxlen and all(type(v) is int and lo<=v<=hi for v in seq)
def main(capture=False,extra=False):
    with tempfile.TemporaryDirectory() as t:
        so=Path(t)/'station.so'
        subprocess.run(['cc','-O2','-std=c99','-shared','-fPIC',str(ROOT/'spec/readback.c'),'-o',str(so)],check=True,timeout=30)
        fn=ct.CDLL(str(so)).measurement;w=ct.c_int64;fn.argtypes=[ct.POINTER(w),w]*3;fn.restype=w
        def read(v,q,c):
            a=[]
            for ar in [v,q,c]:a.extend([(w*len(ar))(*ar),len(ar)])
            return int(fn(*a))
        seeds=[2163865,3415155944,9515246611,82309553421,12106645434257] if extra else SEEDS
        seen=set();longest=0.
        for i,seed in enumerate(seeds):
            level=(1+i%4) if extra else STAGES[i];data=profiles.make(seed,level)
            c,lo,hi,planted,qs=[data[x] for x in ('config','lo','hi','planted','probes')]
            if not (vals(c) and vals(lo,maxlen=96) and vals(hi,maxlen=96) and vals(planted,maxlen=96) and 0<len(lo)==len(hi)==len(planted)
                and 0<len(qs)<=256 and all(vals(q) for q in qs) and all(l<=p<=h for l,h,p in zip(lo,hi,planted))):raise ValueError(f'profile {seed} outside public bounds')
            obs=[dict(probe=q,reading=read(planted,q,c)) for q in qs]
            if len(json.dumps(obs))>1000000:raise ValueError('observation table too large')
            job=dict(config=c,bounds=list(map(list,zip(lo,hi))),observations=obs)
            with tempfile.TemporaryDirectory() as scratch:
                folder=Path(scratch);folder.chmod(0o755);inp=folder/'line.json';inp.write_text(json.dumps(job));inp.chmod(0o644)
                start=time.monotonic()
                p=subprocess.run([sys.executable,'-B','/work/recover.py',str(inp)],cwd=folder,user=65534,group=65534,extra_groups=(),timeout=75,capture_output=True,env={'LC_ALL':'C.UTF-8','PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','OPENBLAS_NUM_THREADS':'1'})
                longest=max(longest,time.monotonic()-start)
                if p.returncode:raise ValueError(f'seed {seed} level {level}: {p.stderr[-650:]!r}')
                v=json.loads(p.stdout)
            if not (vals(v,maxlen=96) and len(v)==len(lo) and all(l<=x<=h for l,h,x in zip(lo,hi,v)) and all(read(v,q,c)==r['reading'] for q,r in zip(qs,obs))):raise ValueError(f'bounds or readback mismatch, seed={seed} level={level}')
            seen.add(tuple(r['reading'] for r in obs))
            if i==0 and capture:
                (Path('/capture')/'example.json').write_text(json.dumps(job,indent=1)+'\n')
                (Path('/capture')/'example-result.json').write_text(json.dumps(v)+'\n')
        if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(seen),slowest=longest)))
        print(f'{len(seeds)} independent commissioning jobs matched')
if __name__=='__main__':main()
