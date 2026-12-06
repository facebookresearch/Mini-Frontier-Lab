"""Capture ordinary independent row metrics through the existing native ABI build and oracle."""
from windowwork import build
from live import *
import concurrent.futures as F
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(7);seen=set()
    while True:
        for f in (R/'windowdesign').glob('*.py'):
            s=f.stem;key=(s,f.stat().st_mtime_ns)
            if key in seen or (R/'candidates'/s).exists():continue
            seen.add(key)
            def go(f):
                s=f.stem;src=f.read_text()
                (R/'ideas'/s).write_text('windowabi|'+s.replace('-',' '))
                try:
                    z=build(s,src)
                    print('DESIGNED',s,z,flush=True)
                except Exception as e:
                    (R/'windowdesign'/(s+'.error')).write_text(repr(e)[-2200:]);print('DESIGNERR',s,repr(e)[-260:],flush=True)
            ex.submit(go,f)
        time.sleep(4)
