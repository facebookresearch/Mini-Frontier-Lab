from rounds import *
def one(c):
    waitfor(lambda:(D/f'd1_{c}.jsonl').exists() and (X/'specs'/f'{SHORT[c]}_base.json').exists())
    s=load_spec(c,'base');ck='dm_'+SHORT[c]
    j=job(dict(id='zycache_'+ck,method='call',module='mirrorcache',character=c,init=s['file'],scale=s['scale'],
               data=str(D/f'd1_{c}.jsonl'),cache=ck),'3u')
    join([j])
    fitrun(c,'mirror',ck,s['file'],init_scale=s['scale'],pr='3v',steps=305,lr=.0105,l2=.12,w_cap=1.65,
        layout=[[.21,.09,0,.70],[0,0,.07,.93],[.30,.06,0,.64],[.86,.04,0,.10],[.84,.05,0,.11],
                [0,.12,.53,.35],[0,.48,.08,.44]],
        ce=[.15,.03,.07,.19,.18,.83,.66])
    screen(c,'mirror','full',prio='4n')
if __name__=='__main__':
    shutil.copy(ROOT/'mirrorcache.py',W/'mirrorcache.py')
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
