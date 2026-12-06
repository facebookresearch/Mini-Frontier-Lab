from pack import *
from single import only_code
from cleanfiles import python
import time
def one(it):
    s,m,b=it;p=R/'mk/raw'/(s+'.py');e=R/'mk/err'/s;e.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text(m+'|'+b);err=''
    for a in range(4):
        try:
            if not a and p.exists():src=p.read_text()
            else:
                msg='Write the complete module for '+s+'. Domain brief: '+b
                if p.exists():msg+='\nRepair this prior module after a real compiler/execution failure. Preserve the core project and coverage.\n'+p.read_text()+'\nFailure:\n'+err
                src=python(only_code((R/'make.prompt').read_text(),msg,'d',False,10500,.56 if not a else .30),'cases');compile(src,s,'exec');p.write_text(src)
            while not (R/'ctl'/'make-ready').exists():time.sleep(2)
            from makework import build
            print('MAKE',s,build(s,src),flush=True);return
        except Exception as z:
            err=traceback.format_exc()[-1750:];wr(e/f'try{a}',err);print('MAKEERR',s,a,repr(z)[:155],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(int(sys.argv[1]));seen=set()
    while True:
        for l in (R/'make-seeds').read_text().splitlines():
            it=l.split('|',2)
            if len(it)==3 and it[0] not in seen:seen.add(it[0]);ex.submit(one,it)
        time.sleep(2)
