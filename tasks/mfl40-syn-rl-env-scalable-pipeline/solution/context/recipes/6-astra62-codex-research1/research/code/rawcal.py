from rawquality import *
from ruling import locate
import concurrent.futures as F
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(11);seen=set()
    while True:
        for f in (R/'outcomes').glob('*.json'):
            v=read(f,{})
            if v.get('category')!='unresolved' or v.get('agent_exit') not in ('Submitted','LimitsExceeded','RepeatedFormatError'):continue
            s=v['slug'];dg=v['dg']
            if (s,dg) in seen or (O/s/(dg+'.json')).exists():continue
            p=locate(s,dg)
            if p:seen.add((s,dg));ex.submit(one,p)
        time.sleep(11)
