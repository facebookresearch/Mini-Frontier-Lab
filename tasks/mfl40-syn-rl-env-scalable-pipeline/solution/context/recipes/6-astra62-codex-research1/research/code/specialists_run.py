from proofwork import build
from live import *
import concurrent.futures as F
def worker(f):
    s=f.stem;src=f.read_text()
    if (R/'candidates'/s).is_dir():return
    try:
        raw=R/'specialist-receipts';raw.mkdir(exist_ok=True)
        if not (R/'ideas'/s).exists():(R/'ideas'/s).write_text('proofscale|'+s.replace('-',' '))
        z=build(s,src);js(raw/(s+'.json'),dict(ok=True,summary=z));print('SPECIALIST',s,z,flush=True)
    except Exception as e:
        js(R/'specialist-receipts'/(s+'.json'),dict(ok=False,reason=str(e)[-1400:]));print('SPECERR',s,repr(e)[-880:],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(7);seen=set()
    while True:
        for f in (R/'specialists').glob('*.py'):
            key=(f.name,f.stat().st_mtime_ns)
            if key not in seen:seen.add(key);ex.submit(worker,f)
        time.sleep(4)
