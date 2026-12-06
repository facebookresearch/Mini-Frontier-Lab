"""Replay each incoming job and check the returned witness by its defining relation."""
import gzip,json,os,resource,subprocess,sys,tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics
def limits():
    resource.setrlimit(resource.RLIMIT_CPU,(60,61))
def check(job):
    with tempfile.TemporaryDirectory() as td:
        d=Path(td);d.chmod(0o755);inp=d/'order.json'
        inp.write_text(json.dumps(job,allow_nan=False));inp.chmod(0o644)
        p=subprocess.run([sys.executable,'/work/recover.py',str(inp)],cwd=d,user=65534,group=65534,extra_groups=(),
             env={'PATH':'/usr/local/bin:/usr/bin:/bin','HOME':'/tmp','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'},
             preexec_fn=limits,timeout=150,capture_output=True)
        if p.returncode:raise RuntimeError(p.stderr[-500:])
        answer=json.loads(p.stdout);json.dumps(answer,allow_nan=False)
        if not semantics.accept(job,answer):raise ValueError('invalid reconstruction')
def main():
    with gzip.open(ROOT/'intake.jsonl.gz','rt') as stream:
        for i,l in enumerate(stream):
            try:check(json.loads(l))
            except Exception as e:raise RuntimeError(f'intake row {i+1}') from e
    print('All intake jobs have valid recoveries')
if __name__=='__main__':main()
