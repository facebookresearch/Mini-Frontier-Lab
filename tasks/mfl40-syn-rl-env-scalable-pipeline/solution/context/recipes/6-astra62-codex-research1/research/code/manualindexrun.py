from indexwork import build
from live import *
import concurrent.futures as F
def j(p):
    try:
        s=p.stem
        if not (R/'candidates'/s).exists():print('MANUAL_INDEX',s,build(s,p.read_text()),flush=True)
    except Exception:traceback.print_exc()
if __name__=='__main__':
    with F.ThreadPoolExecutor(3) as ex:list(ex.map(j,(R/'specialindex').glob('*.py')))
