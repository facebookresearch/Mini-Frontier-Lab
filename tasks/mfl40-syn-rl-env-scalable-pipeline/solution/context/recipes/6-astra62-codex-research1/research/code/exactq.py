"""No-hints all-file reader on exact revised copies, separate from original-only quality runs."""
from qstraight import one,Q
from live import *
import concurrent.futures as F
if __name__=='__main__':
    seen=set();ex=F.ThreadPoolExecutor(12)
    while True:
        rows=read(R/'selection/manifest.json',{}).get('rows',[]);todo=[]
        for x in rows:
            p=Path(x['path']);s=x['s'];dg=x['dg']
            if not x['final'] or (s,dg) in seen or (Q/s/(dg+'.json')).is_file():continue
            z=sum(f.stat().st_size for f in p.rglob('*') if f.is_file())
            if z>140000:continue
            todo.append((x['source'] not in ('independent-semantic-correction','executable-input-profile','verified-minimal-pair','residual-exhaustive-queries'),z>68000,-x['p'],p,dg))
        for _,__,___,p,dg in sorted(todo)[:max(0,20-ex._work_queue.qsize())]:
            seen.add((p.name,dg));ex.submit(one,p,dg)
        time.sleep(15)
