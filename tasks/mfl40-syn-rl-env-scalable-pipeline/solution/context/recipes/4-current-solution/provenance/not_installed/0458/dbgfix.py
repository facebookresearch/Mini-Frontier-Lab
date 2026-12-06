import asyncio, json, sys
sys.argv=['x']
import harden, orch4
from common import *
async def main():
    slug='bash-bc-floating-rounding'
    d=harden.CANDS/slug
    files=read_task(harden.POOL/slug)
    t=(d/'h0'/'tasks'/slug/'tests'/'test_outputs.py').read_text()
    app=t.split(harden.SEP)[-1]
    report=(d/'h0'/'report.txt').read_text()
    import inspect
    src=inspect.getsource(harden.harden)
    i=src.find('pkg =') ; print(src[i:i+300])
    order=[k for k in files]
    pkg=render_files(files, order)
    content, fin, usage = await chat([{"role": "user", "content": harden.FIX.format(files=pkg, appendix=app, report=report[:9000])}], max_tokens=20000, effort="low", temperature=0.4, tag="dbg")
    print(fin, usage)
    print(content[:1500]); print('.....'); print(content[-600:])
    pf=parse_files(content or "")
    print(list(pf.keys()))
    s = await session(); await s.close()
asyncio.run(main())
