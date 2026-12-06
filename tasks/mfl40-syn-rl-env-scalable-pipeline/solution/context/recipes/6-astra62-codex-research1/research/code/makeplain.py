from makefront import transform
from makework import build
from single import only_code
from cleanfiles import python
from live import *
import concurrent.futures as F
A=R/'makeplain';(A/'raw').mkdir(parents=True,exist_ok=True);(A/'err').mkdir(exist_ok=True)
def one(line):
    s,b=line.split('|',1);p=A/'raw'/(s+'.py');d=A/'err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).is_dir():return
    (R/'ideas'/s).write_text('make|'+b);err=''
    for a in range(3):
        try:
            if a==0 and p.exists():src=p.read_text()
            else:
                msg='Develop '+s+': '+b
                if p.exists():msg+='\nRepair the previous module after a compiler or differential error. Do not drop substantial policy steps or varied cases.\n'+p.read_text()+'\nFailure: '+err
                src=python(only_code((R/'makefront.prompt').read_text(),msg,'d',False,9400,.5 if not a else .25),'cases');compile(src,s,'exec');p.write_text(src)
            v=build(s,transform(src));v['author_variant']='statements';js(R/'meta'/(s+'.json'),v);print('MAKESTMT',s,v,flush=True);return
        except Exception as e:err=traceback.format_exc()[-1600:];(d/f'try{a}').write_text(err);print('MAKESTMTERR',s,repr(e)[:140],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(27) as ex:list(ex.map(one,(R/'makefront-domains').read_text().splitlines()))
