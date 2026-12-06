from ops import *
from newdata import build
from evaluate import queue,finish,stats
from concurrent.futures import ThreadPoolExecutor
import threading
def target(c,kind):
    names={'base':{'pirate':('pirate_r6','t_pirate_r6',1.),'butler':('z_but_B2','zt_but_B2',1.),
         'science_teacher':('z_sci_B4n','zt_sci_B4n',1.),'terse_engineer':('terse_engineer_r6','t_terse_engineer_r6',1.),
         'rhyming_poet':('rhyming_poet_r5','t_rhyming_poet_r5',.95)},
         'r3':{c:(c+'_r3','t_'+c+'_r3',1.) for c in C},
         'r6':{c:(c+'_r6','t_'+c+'_r6',1.) for c in C}}
    n,j,g=names[kind][c]
    return S/(n+'.last.pt'),j,g
def cache(f,c,id,prio='2s',**kw):
    j=job(dict(id='zyc_'+id,task='cache',character=c,method='call',module='projection',data=str(f),cache=id,**kw),prio)
    return j
def project(c,id,ck,p,pr='2u',**kw):
    a=dict(name=id,init=str(p),cache=ck,seed=480,steps=310,lr=.012,budget=4400)
    a.update(kw)
    return job(dict(id='zyt_'+id,task='fit',character=c,method='call',module='projection',args=a),pr)
def save_spec(c,name,file,scale=1.):
    d=X/'specs';d.mkdir(exist_ok=True)
    path=d/f'{SHORT[c]}_{name}.json'
    tmp=path.with_name(path.name+'.'+str(os.getpid())+'.'+str(threading.get_ident())+'.tmp')
    tmp.write_text(json.dumps(dict(c=c,name=name,file=str(file),scale=scale)));os.replace(tmp,path)
def load_spec(c,name):
    return json.loads((X/'specs'/f'{SHORT[c]}_{name}.json').read_text())
def screen(c,name,which='short',prio='5s'):
    if os.environ.get('RSI_FIXED')=='1':return
    s=load_spec(c,name); kw=dict(vec=s['file'],scale=s['scale'],priority=prio)
    if which=='short':ids=queue(c,name,seed=372,items=False,**kw)
    else:ids=queue(c,name,**kw)
    finish(ids)
def fitrun(c,alias,ck,start,init_scale=1.,pr='3k',**kw):
    id=alias+'_'+SHORT[c]
    j=project(c,id,ck,start,init_scale=init_scale,pr=pr,**kw)
    join([j]);p=S/(id+'.last.pt');save_spec(c,alias,p)
    return p
def base_eval(c):
    p,j,s=target(c,'base');waitfor(lambda:done(j));save_spec(c,'base',p,s)
    ids=queue(c,'base',p,s,priority='5a')
    cf=queue(c,'base',p,s,sp='cf',priority='7d')
    join(ids);finish(ids);finish(cf)
def pilot(c):
    # The data version is fixed at original/guide/rich dev rows, ten synthetic chunks (round 3) and capx.
    if done('zyt_proj0_'+SHORT[c]) and (X/'specs'/f'{SHORT[c]}_proj0.json').is_file():return
    waitfor(lambda: (W/'data'/f'{c}_r3_dev.jsonl').exists() and (J/f'zyrich_{SHORT[c]}.jsonl').exists())
    f=build(c,'d0')
    ck='d0_'+SHORT[c]
    cj=cache(f,c,ck,'1r');join([cj])
    parent,pg,_=target(c,'r3');waitfor(lambda:done(pg))
    fitrun(c,'proj0',ck,parent,pr='1v',steps=350,lr=.020)
    screen(c,'proj0',which='short',prio='1z')
def full(c):
    from newdata import full_corpus
    f=full_corpus(c);ck='d1_'+SHORT[c];cj=cache(f,c,ck,'2r');join([cj])
    p,pg,g=target(c,'base');waitfor(lambda:done(pg))
    p1=fitrun(c,'proj1',ck,p,init_scale=g,pr='2s',steps=380,lr=.013,w_cap=1.6)
    screen(c,'proj1',which='full',prio='3s')
def start():
    # Drivers never run GPU work themselves; the resource-bound queue owns one frozen instance of Muse per device.
    shutil.copy(ROOT/'projection.py',W/'projection.py')
    funcs=[(pilot,c) for c in ['terse_engineer','science_teacher']]+[(base_eval,c) for c in C]+[(full,c) for c in C]
    with ThreadPoolExecutor(len(funcs)) as ex:
        fut=[ex.submit(fn,c) for fn,c in funcs]
        for f in fut:f.result()
    note('main projection rounds and baseline dev runs done')
if __name__=='__main__':start()
