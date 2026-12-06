"""Fresh-import the current family-specific input and wording configuration for genuinely new targets."""
from live import *
import concurrent.futures as F
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(24);seen=set()
    def run(p):
        z=subprocess.run([sys.executable,'-c',"from derive import one;from pathlib import Path;import sys;one(Path(sys.argv[1]))",str(p)],cwd=R,capture_output=True,timeout=3900)
        print('LATEREVIEW',p.name,z.returncode,z.stdout.decode(errors='replace')[-150:],flush=True)
    while True:
        for p in (R/'admitted').iterdir():
            if p.name in seen or method(p.name) not in ('indexlog','proofscale','windowabi','make') or (R/'derivedmeta'/(p.name+'.json')).exists():continue
            if method(p.name)=='make' and (R/'derivejudgments'/p.name/'create.json').exists():continue
            seen.add(p.name);ex.submit(run,p)
        time.sleep(7)
