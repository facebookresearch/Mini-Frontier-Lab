from rounds import *
def one(c):
    waitfor(lambda:(D/f'd1_{c}.jsonl').exists() and (X/'specs'/f'{SHORT[c]}_base.json').exists())
    s=load_spec(c,'base');j=job(dict(id='zygeom_'+SHORT[c],method='call',module='orthofit',character=c,short=SHORT[c],
                                    init=s['file'],scale=s['scale']),'3u')
    join([j])
    for n in ['sharp','guard']:save_spec(c,n,S/f'{n}_{SHORT[c]}.last.pt')
    if os.environ.get('RSI_FIXED')=='1':return
    ids=[]
    for n in ['sharp','guard']:
        s=load_spec(c,n);ids+=queue(c,n,s['file'],seed=372,items=False,priority='4w')
    finish(ids)
if __name__=='__main__':
    shutil.copy(ROOT/'orthofit.py',W/'orthofit.py')
    with ThreadPoolExecutor(5) as ex:list(ex.map(one,C))
