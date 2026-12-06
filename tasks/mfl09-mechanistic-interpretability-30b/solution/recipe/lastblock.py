"""Measure the native block-24 direction found in the controlled transport probe as a standalone vector."""
from rounds import *
from evaluate import readscore,compare,idof
from intact import form,nominate
def baseline_ready(c,n):
    if n=='last4':form(c,'r4');return 'r4'
    p,j,g=target(c,'base');waitfor(lambda:done(j));save_spec(c,'base',p,g);return 'base'
def one(c,n='last4',again=True):
    fixed=os.environ.get('RSI_FIXED')=='1';s=SHORT[c];ck='d0_'+s
    if fixed:
        waitfor(lambda:(W/'data'/f'{c}_r3_dev.jsonl').is_file() and (J/f'zyrich_{s}.jsonl').is_file())
        if not done('zyc_'+ck):join([cache(build(c,'d0'),c,ck,'2e')])
    waitfor(lambda:done('zyc_'+ck))
    if not fixed and n=='last4':
        waitfor((X/f'transport_{c}.json').exists)
        cal=json.loads((X/f'transport_{c}.json').read_text())['held']['step24']
        if cal['reply_target_change']>=-.04 or max(cal['arith_kl'],cal['reason_kl'])>=.030:return
    parent=baseline_ready(c,n);b=load_spec(c,parent)
    shutil.copy(ROOT/'transport.py',W/'transport.py');name=n+'_'+s
    j=job(dict(id='zyt_'+name,method='call',module='transport',task='nudge',character=c,
               args=dict(name=name,init=b['file'],scale=b['scale'],cache=ck)),'0zu')
    join([j]);save_spec(c,n,S/(name+'.last.pt'))
    if fixed:return
    cal=json.loads((X/(name+'_calibration.json')).read_text())
    if cal['reply_target_change']>=-.025 or max(cal['arith_kl'],cal['reason_kl'])>=.04:
        note('native step missed calibration',c,n,cal);return
    ids=queue(c,n,S/(name+'.last.pt'),seed=372,items=False,priority='0zq')
    finish(ids);waitfor((J/(idof(c,parent,'sc',372)+'.jsonl')).exists)
    one_seed=lambda al:{k:v for k,v in readscore(c,al,'sc').items() if k[1]==372}
    v=compare(one_seed(n),one_seed(parent));a,h=v['a'],v['h']
    yes=a['d']+.55*a['se']>=.045 and h['d']+.60*h['se']>=-.07
    (X/(name+'_trial.json')).write_text(json.dumps(dict(parent=parent,advanced=yes,differences=v),indent=2)+'\n')
    note('native step',c,n,'adherence',round(a['d'],4),'coherence',round(h['d'],4),'advance',yes)
    if yes:
        nominate(c,n);full=queue(c,n,S/(name+'.last.pt'),priority='4c')
        # Do not hold back a new gradient at the stronger starting policy while the two-seed screen is in queue.
        if n=='last4' and again:
            with ThreadPoolExecutor(1) as ex:
                pending=ex.submit(finish,full);one(c,'lastbase',False);pending.result()
        else:finish(full)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(one,['science_teacher','terse_engineer']))
