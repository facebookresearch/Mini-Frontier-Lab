from pack import *
from single import only_code
from cleanfiles import python
def one(line):
    s,b=line.split('|',1);p=R/'index/raw'/(s+'.py');d=R/'index/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text('indexlog|'+b);err=''
    for a in range(4):
        try:
            if not a and p.exists():src=p.read_text()
            else:
                msg='Project '+s+': '+b
                if p.exists():msg+='\nRepair the previous module after actual compilation/differential/performance failure. Keep genuine dynamic engineering problem and varied workloads.\n'+p.read_text()+'\nObserved failure: '+err
                src=python(only_code((R/'index.prompt').read_text(),msg,'d',False,14500,.52 if not a else .26),'cases');compile(src,s,'exec');p.write_text(src)
            while not (R/'ctl'/'index-ready').exists():time.sleep(2)
            from indexwork import build
            print('INDEX',s,build(s,src),flush=True);return
        except Exception as e:err=traceback.format_exc()[-1800:];wr(d/f'try{a}',err);print('INDEXERR',s,a,repr(e)[:155],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(one,(R/'index-domains').read_text().splitlines()))
