"""Late-added families go directly through measured policy writing plus independent review."""
from derive import one
from live import *
import concurrent.futures as F
if __name__=='__main__':
  ex=F.ThreadPoolExecutor(22);seen=set()
  while True:
    for p in (R/'admitted').iterdir():
        if p.name not in seen and method(p.name) in ('windowabi','indexlog','make','proofscale') and not (R/'derivedmeta'/(p.name+'.json')).exists():
            seen.add(p.name);ex.submit(one,p)
    time.sleep(5)
