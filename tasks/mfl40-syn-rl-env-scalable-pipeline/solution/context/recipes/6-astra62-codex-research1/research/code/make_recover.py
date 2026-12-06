from makework import build
from live import *
import concurrent.futures as F
def tryit(p):
    try:
        if not (R/'candidates'/p.stem).exists():print('RECOVER',p.stem,build(p.stem,p.read_text()),flush=True)
    except Exception as e:print('STILL',p.stem,repr(e)[:150],flush=True)
if __name__=='__main__':
    x=F.ThreadPoolExecutor(5);seen=set()
    while True:
        for p in (R/'mk/raw').glob('*.py'):
            s=p.stem;key=(s,p.stat().st_mtime_ns)
            if key in seen or (R/'candidates'/s).exists():continue
            if not any('bad expr []' in t.read_text() for t in (R/'mk/err'/s).glob('try*')):continue
            seen.add(key);x.submit(tryit,p)
        time.sleep(6)
