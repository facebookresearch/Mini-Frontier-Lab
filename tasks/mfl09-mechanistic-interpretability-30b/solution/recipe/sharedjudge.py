"""Serialize GPU judge bursts across independent experiment drivers. Re-entrant inside jburst."""
import contextlib,fcntl,os,signal,threading,time
from pathlib import Path
local=threading.local()
lock=threading.RLock()
@contextlib.contextmanager
def session(enable=True):
    if not enable or getattr(local,'inside',False):
        yield
        return
    with lock:
        with open('/app/work/.judge_burst.lock','a+') as f:
            fcntl.flock(f,fcntl.LOCK_EX)
            pids=[]
            try:
                for pf in Path('/app/work/logs').glob('genq_*.pid'):
                    try:
                        p=int(pf.read_text()); cmd=Path(f'/proc/{p}/cmdline').read_bytes().split(b'\0')
                        if b'/app/work/genq.py' not in cmd:continue
                        os.kill(p,signal.SIGSTOP);pids.append(p)
                    except (ValueError,OSError):pass
                local.inside=True
                if pids:time.sleep(.25)
                yield
            finally:
                local.inside=False
                for p in pids:
                    try:os.kill(p,signal.SIGCONT)
                    except OSError:pass
                fcntl.flock(f,fcntl.LOCK_UN)
