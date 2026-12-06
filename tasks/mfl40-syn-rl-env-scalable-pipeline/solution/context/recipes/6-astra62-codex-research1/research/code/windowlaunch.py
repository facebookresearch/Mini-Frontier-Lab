from pack import *
from single import only_code
from cleanfiles import python
def one(line):
    s,b=line.split('|',1);p=R/'window/raw'/(s+'.py');d=R/'window/err'/s;d.mkdir(exist_ok=True)
    if (R/'candidates'/s).exists():return
    (R/'ideas'/s).write_text('windowabi|'+b);err=''
    for a in range(4):
        try:
            if not a and p.exists():src=p.read_text()
            else:
                msg='Project '+s+': '+b
                if p.exists():msg+='\nRepair previous code after observed failure. Keep an efficient associative summary and intact statistical goal.\n'+p.read_text()+'\nFailure: '+err
                src=python(only_code((R/'window.prompt').read_text(),msg,'d',False,12500,.48 if not a else .24),'cases');compile(src,s,'exec');p.write_text(src)
            while not (R/'ctl'/'window-ready').exists():time.sleep(2)
            from windowwork import build
            print('WINDOW',s,build(s,src),flush=True);return
        except Exception as e:err=traceback.format_exc()[-1750:];wr(d/f'try{a}',err);print('WINERR',s,a,repr(e)[:145],flush=True)
if __name__=='__main__':
    with F.ThreadPoolExecutor(int(sys.argv[1])) as ex:list(ex.map(one,(R/'window-domains').read_text().splitlines()))
