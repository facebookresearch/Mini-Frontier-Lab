from flowwork import build_policy
from amendcompile import source,compact
from single import only_code
from cleanfiles import python
from live import *
from audit import footer
import concurrent.futures as F
A=R/'amend';(A/'raw').mkdir(parents=True,exist_ok=True);(A/'err').mkdir(exist_ok=True);(R/'lineages').mkdir(exist_ok=True)
def one(p):
    old=p.name;s=old[:40].rstrip('-')+'-reconciled';m='flowxml';raw=A/'raw'/(s+'.py');d=A/'err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).is_dir():return
    (R/'lineages'/s).write_text(old);brief='Amendment-aware successor to '+old+': '+(R/'ideas'/old).read_text().split('|',1)[1]
    (R/'ideas'/s).write_text(m+'|'+brief);err=''
    for a in range(3):
        try:
            if not a and raw.exists():src=raw.read_text()
            else:
                prompt=(R/'amend.prompt').read_text()+'\nImperative expression/statement syntax:\n'+(R/'flow_prompt').read_text().split('FLOW is one literal',1)[-1].split('Define cases',1)[0]+'\nXML expressions:\n'+(R/'flow_xml_prompt').read_text().split('Additional **FLOW expression operators**:',1)[1].split('Use ONLY',1)[0]
                msg='PRIMARY PROJECT '+old+'\n'+(p/'instruction.md').read_text().split(footer(m,old),1)[0]+'\nPUBLIC TRANSFORM:\n'+(p/'environment/work/model.py').read_text()[:13800]+'\nEXAMPLE:\n'+(p/'environment/work/example.xml').read_text()[:1300]+'\nRESULT:\n'+(p/'environment/work/example-result.xml').read_text()[:1900]
                if raw.exists():msg+='\nCorrect earlier failed extension while keeping the same real intent:\n'+raw.read_text()+'\nProblem: '+err
                src=python(only_code(prompt,msg,'d',False,12500,.54 if not a else .30),'policies');compile(src,s,'exec');raw.write_text(src)
            doc,pub,comp,fx=source(p,src);rec=build_policy(s,m,src,doc,pub,comp,fx,override=compact(comp),paired=True)
            print('AMEND',s,rec,flush=True);return
        except Exception as e:
            err=traceback.format_exc()[-1700:];(d/f'try{a}').write_text(err);print('AMENDERR',s,a,repr(e)[:135],flush=True)
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(int(sys.argv[1]));seen=set()
    while True:
        arr=[p for p in (R/'admitted').iterdir() if method(p.name)=='flowxml' and not (R/'lineages'/p.name).exists() and p.name not in seen]
        arr.sort(key=lambda p:(int(read(R/'meta'/(p.name+'.json'),{}).get('ir_size',200)>380),read(R/'meta'/(p.name+'.json'),{}).get('max_cpu',0)))
        for p in arr[:max(0,int(sys.argv[1])*2-ex._work_queue.qsize())]:
            if len(seen)>=105:break
            seen.add(p.name);ex.submit(one,p)
        time.sleep(9)
