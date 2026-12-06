from flowwork import build_policy
from amendcompile import source,compact
from single import only_code
from cleanfiles import python
from live import *
from audit import footer
import concurrent.futures as F
A=R/'amendpy';(A/'raw').mkdir(parents=True,exist_ok=True);(A/'err').mkdir(exist_ok=True)
def one(p):
    old=p.name;s=old[:42].rstrip('-')+'-overlay';m='flowxml';raw=A/'raw'/(s+'.py');d=A/'err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).is_dir():return
    (R/'lineages'/s).write_text(old);(R/'ideas'/s).write_text(m+'|Downstream reconciliation after '+(R/'ideas'/old).read_text().split('|',1)[1]);err=''
    for a in range(3):
        try:
            if not a and raw.exists():src=raw.read_text()
            else:
                msg='PRIMARY '+old+'\n'+(p/'instruction.md').read_text().split(footer(m,old),1)[0]+'\nPROTOTYPE:\n'+(p/'environment/work/model.py').read_text()[:14900]+'\nSOURCE:\n'+(p/'environment/work/example.xml').read_text()[:1700]+'\nPRIMARY OUTPUT:\n'+(p/'environment/work/example-result.xml').read_text()[:2050]
                if raw.exists():msg+='\nCorrect previous proposal to preserve the substantive engineering functionality.\n'+raw.read_text()+'\nExecution/compile evidence: '+err
                src=python(only_code((R/'amendpython.prompt').read_text(),msg,'d',False,9500,.54 if not a else .27),'policies');compile(src,s,'exec');raw.write_text(src)
            doc,pub,comp,fx=source(p,src);rec=build_policy(s,m,src,doc,pub,comp,fx,override=compact(comp),paired=True)
            print('AMENDPY',s,rec,flush=True);return
        except Exception as e:
            err=traceback.format_exc()[-1850:];(d/f'try{a}').write_text(err);print('AMENDPYERR',s,a,repr(e)[:170],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(36);seen=set()
    while True:
        arr=[]
        for p in (R/'admitted').iterdir():
            if method(p.name)!='flowxml' or (R/'lineages'/p.name).exists() or p.name in seen:continue
            old=p.name[:40].rstrip('-')+'-reconciled'
            if (R/'candidates'/old).exists():continue
            if (R/'amend/err'/old/'try0').exists():arr.append(p)
        arr.sort(key=lambda p:hashlib.sha256(p.name.encode()).hexdigest())
        for p in arr[:max(0,50-ex._work_queue.qsize())]:
            if len(seen)>=56:break
            seen.add(p.name);ex.submit(one,p)
        time.sleep(12)
