from pack import *
from single import only_code
from cleanfiles import python
def one(line):
    s,b=line.split('|',1);p=R/'proof/raw'/(s+'.py');d=R/'proof/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text('proofscale|'+b);err=''
    for a in range(4):
        try:
            if not a and p.exists():src=p.read_text()
            else:
                msg='Project '+s+': '+b
                if p.exists():msg+='\nRepair previous module; keep all core mechanisms, actual scale and independent certificate:\n'+p.read_text()+'\nReal failure: '+err
                src=python(only_code((R/'proof.prompt').read_text(),msg,'d',a==2,15500,.48 if not a else .24),'certified');compile(src,s,'exec');p.write_text(src)
            while not (R/'ctl'/'proof-ready').exists():time.sleep(2)
            from proofwork import build
            print('PROOF',s,build(s,src),flush=True);return
        except Exception as e:err=traceback.format_exc()[-1500:];wr(d/f'try{a}',err);print('PROOFERR',s,a,repr(e)[:125],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(one,(R/'proof-domains').read_text().splitlines()))
