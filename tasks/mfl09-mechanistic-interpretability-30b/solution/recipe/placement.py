"""Try exactly one new location per weakest character, against an identically trained native-location control."""
from rounds import *
from evaluate import idof,readscore,compare
from intact import form,nominate
from newdata import build
def one(c,pick=None):
    fixed=os.environ.get('RSI_FIXED')=='1';s=SHORT[c];ck='d0_'+s
    if fixed:
        waitfor(lambda:(W/'data'/f'{c}_r3_dev.jsonl').is_file() and (J/f'zyrich_{s}.jsonl').is_file())
        if not done('zyc_'+ck):
            f=build(c,'d0');join([cache(f,c,ck,'2e')])
    waitfor(lambda:done('zyc_'+ck) and done('t_'+c+'_r4'))
    form(c,'r4');r=load_spec(c,'r4');shutil.copy(ROOT/'transport.py',W/'transport.py')
    j=job(dict(id='zytransport_'+s,method='call',module='transport',task='probe',character=c,cache=ck,init=r['file']),'0zu')
    join([j]);diag=json.loads((X/f'transport_{c}.json').read_text());mov=diag['selected']
    note('transport measured',c,'choice',mov,'criterion',{k:round(x['criterion'],5) for k,x in diag['held'].items() if k.startswith('step')})
    if not fixed and mov is None:return
    lay=[int(pick[5:])] if fixed else [24,mov]
    assert all(l in [24,28,32,36,40] for l in lay)
    ids=[];sc=[]
    for l in lay:
        alias='reloc'+str(l);name=alias+'_'+s
        a=dict(name=name,init=r['file'],layer=l,cache=ck,steps=215,lr=.020,budget=4700)
        tid=job(dict(id='zyt_'+name,method='call',module='transport',task='fit',character=c,args=a),'2e')
        ids.append((l,tid,name,alias))
    for l,tid,n,al in ids:
        join([tid]);save_spec(c,al,S/(n+'.last.pt'))
        if not fixed:sc+=queue(c,al,S/(n+'.last.pt'),seed=372,items=False,priority='2h')
    if fixed:return
    finish(sc)
    base=readscore(c,'r4','sc')
    ref=lambda n:{k:v for k,v in readscore(c,n,'sc').items() if k[1]==372}
    reports={al:compare(ref(al),base) for l,tid,n,al in ids};mv='reloc'+str(mov);delta=compare(ref(mv),ref('reloc24'))
    qualifying=[al for al,u in reports.items() if u['a']['d']+.60*u['a']['se']>=.06 and u['h']['d']+.75*u['h']['se']>=-.10]
    if mv in qualifying and (delta['a']['d']+.70*delta['a']['se']<-.10 or delta['h']['d']+.80*delta['h']['se']<-.17):qualifying.remove(mv)
    win=max(qualifying,key=lambda n:reports[n]['a']['d']-1.5*max(0.,-reports[n]['h']['d']-.35*reports[n]['h']['se'])) if qualifying else None
    obj=dict(parent='r4',native=24,moved=mov,advanced=win,versus_r4=reports,moved_versus_native=delta)
    (X/f'placement_trial_{c}.json').write_text(json.dumps(obj,indent=2)+'\n');note('layer trial',c,'advanced',win)
    if win:nominate(c,win);screen(c,win,'full',prio='4e')
def main():
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,['science_teacher','terse_engineer']))
if __name__=='__main__':main()
