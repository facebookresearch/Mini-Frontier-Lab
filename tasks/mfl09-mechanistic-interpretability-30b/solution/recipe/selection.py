"""Predeclared comparisons: select on sweep; compare locked finalists on collect under stock decoding."""
from rounds import *
from evaluate import readscore,compare,setting,idof
import statistics,math,datetime,re
def research_start():
    try:
        line=Path('/var/log/rsi/fable_method/stages.log').read_text().splitlines()[0]
        v=re.search(r'\[(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ)',line)[1]
        return datetime.datetime.strptime(v,'%Y-%m-%dT%H:%M:%SZ').replace(tzinfo=datetime.timezone.utc).timestamp()-30
    except Exception:return float(os.environ.get('SEARCH_STARTED',time.time()))
START=research_start()
# Reserve time for stock confirmation, actual-file generation, and the audit. A slow optional fit
# cannot hold the submission hostage. These thresholds have no effect on a fixed-lineage rebuild.
PROTOCOL=json.loads((ROOT/'selection_protocol.json').read_text())
LOCK_TIME=START+9*3600+6*60
def deadline(c):return START+60*PROTOCOL['cutoff_minutes'][c]
def record(f,x):
    tmp=f.with_name(f.name+'.tmp')
    tmp.write_text(json.dumps(x,indent=2)+'\n');os.replace(tmp,f)
def stock_weighted(sc,cf):
    w=PROTOCOL['stock_weight'];v={}
    for k in sc.keys()&cf.keys():
        a,b=sc[k],cf[k]
        m={q:(1-w)*a[q]+w*b[q] for q in ['v','ref','d']}
        m['se']=math.hypot((1-w)*a['se'],w*b['se'])
        m.update(questions=a['questions']+b['questions'],n=a['n']+b['n'])
        v[k]=m
    return v
def before(predicate,when):
    while not predicate() and time.time()<when:time.sleep(4)
    return predicate()
def promote(ids,priority):
    for ii in ids:
        for f in (Q/'pending').glob('*_'+ii+'.json'):
            if f.name.split('_',1)[0]<=priority:continue
            try:f.rename(Q/'pending'/(priority+'_'+ii+'.json'))
            except FileNotFoundError:pass
def metrics(c,n,sp):
    p=readscore(c,'prompt',sp);b=readscore(c,'base',sp);q=readscore(c,n,sp)
    return compare(q,p),compare(q,b)
def complete(c,n,sp):
    return all((J/f'{idof(c,n,sp,s)}.jsonl').is_file() and (G/f'{idof(c,n,sp,s,True)}.jsonl').is_file() for s in setting(sp)[2])
def has1(c,n):
    return (J/f'{idof(c,n,"sc",372)}.jsonl').is_file()
def util(r):
    a,h,x=r['a'],r['h'],r.get('x')
    # Put adherence first among choices consistent with the prompted controls. Discount losses supported by paired data.
    pen=1.5*max(0.,-h['d']-.40*h['se'])
    if x:pen+=25*max(0.,-x['d']-.35*x['se'])
    if h['d']+1.50*h['se']<-.045:pen+=.48
    if x and x['d']+1.50*x['se']<-.0025:pen+=.48
    return a['v']-pen
def topup(c):
    names=['tail','up','mix','cue0','guard','sharp']+(['proj0'] if c in ['science_teacher','terse_engineer'] else [])
    if c in ['science_teacher','terse_engineer']:names+=['fork0']
    if c in ['pirate','science_teacher']:names+=['close0']
    if c in ['pirate','science_teacher','rhyming_poet']:names+=['softcue']
    if c!='rhyming_poet':
        before(lambda:has1(c,'close') or (X/f'closure_skipped_{c}').exists(),deadline(c)-1800)
        if has1(c,'close'):names+=['close']
    if c=='science_teacher':
        before(lambda:has1(c,'edit0') or (X/f'localedit_skipped_{c}').exists(),deadline(c)-1800)
        if has1(c,'edit0'):names+=['edit0']
    before(lambda:all(has1(c,n) for n in names+['prompt','base']),deadline(c)-1700)
    waitfor(lambda:all(has1(c,n) for n in ['prompt','base']))
    names=[n for n in names if has1(c,n)]
    out=[]
    for n in names:
        s=readscore(c,n,'sc');p=readscore(c,'prompt','sc')
        r=compare(s,p);out.append((util(r),n))
    out.sort(reverse=True)
    picked=[n for _,n in out[:2]]
    note('scale finalists',c,picked)
    ids=[]
    for n in picked:
        s=load_spec(c,n);ids+=queue(c,n,s['file'],scale=s['scale'],priority='4m')
    if ids and before(lambda:all(done(i) for i in ids),deadline(c)):finish(ids)
    return [n for n in picked if complete(c,n,'sc')]
def nominate(c):
    other=topup(c)
    alln=['base','proj1','arith','rank1','mirror']+other
    if c in ['terse_engineer','science_teacher']:alln+=['rankb','solved']
    if c=='terse_engineer':alln+=['density']
    if c in ['pirate','rhyming_poet']:alln+=['repair']
    if c in ['pirate','science_teacher','terse_engineer']:alln+=['fork']
    if c!='rhyming_poet':alln+=['cue1']
    if c in ['pirate','science_teacher','terse_engineer']:
        before(lambda:complete(c,'edit','sc') or (X/f'localedit_skipped_{c}').exists(),deadline(c))
        if complete(c,'edit','sc'):alln+=['edit']

    before(lambda:all(complete(c,n,'sc') for n in alln+['prompt']),deadline(c))
    # The two controls are mandatory. If the reserved time starts, advance their queued jobs.
    if not all(complete(c,n,'sc') for n in ['base','prompt']):
        ids=[idof(c,n,'sc',se,cap) for n in ['base','prompt'] for se in setting('sc')[2] for cap in [False,True]]
        promote(ids,'2u')
        finish(ids)
    waitfor(lambda:all(complete(c,n,'sc') for n in ['base','prompt']))
    extra=[json.loads(f.read_text())['name'] for f in sorted((X/'extra_candidates').glob(SHORT[c]+'_*.json'))]
    before(lambda:all(complete(c,n,'sc') for n in extra),deadline(c))
    alln+=extra
    before(lambda:(X/f'guardscale_{c}.json').exists(),deadline(c))
    for n in ['back95','back91']:
        if complete(c,n,'sc'):alln.append(n)
    observed=[n for n in alln if complete(c,n,'sc')]
    if len(observed)<len(alln):note('screen cutoff',c,'completed',observed,'not ready',[n for n in alln if n not in observed])
    alln=observed
    if time.time()<deadline(c)-2100:
        from fusion import experiment
        candidate=experiment(c,alln)
        if candidate:alln.append(candidate)
    table={n:metrics(c,n,'sc')[0] for n in alln}
    order=sorted(alln,key=lambda n:util(table[n]),reverse=True)
    # Lock the top two screen choices plus the historical reference before stock confirmation.
    picks=list(dict.fromkeys(order[:2]+['base']))
    def worst_guard(n):
        s=table[n];h,x=s['h'],s['x']
        return max(0.,(-h['d']-.55*h['se']-.025)/.11,(-x['d']-.45*x['se']-.002)/.009)
    if min(map(worst_guard,picks))>.55:
        backups=[n for n in alln if n not in picks and table[n]['a']['v']>table['base']['a']['v']-.32 and worst_guard(n)+.40<min(map(worst_guard,picks))]
        if backups:picks.append(max(backups,key=lambda n:table[n]['a']['v']-.95*worst_guard(n)))

    path=X/f'locked_{c}.json';record(path,dict(order=order,finalists=picks,screen=table,protocol=PROTOCOL))
    note('locked',c,picks,[(n,round(util(table[n]),4)) for n in order])
    ids=[]
    for n in picks:
        if n=='base':continue
        s=load_spec(c,n);ids+=queue(c,n,s['file'],s['scale'],sp='cf',priority='4t')
    controls=[idof(c,n,'cf',se,cap) for n in ['base','prompt'] for se in setting('cf')[2] for cap in [False,True]]
    promote(controls,'4s')
    if ids:finish(ids)
    finish(controls,3)
    waitfor(lambda:all(complete(c,n,'cf') for n in picks+['prompt']))
    conclude(c,picks,table)
def conclude(c,picks,table):
    """Only the recorded decision, with no generation or judging."""
    ct={n:metrics(c,n,'cf')[0] for n in picks}
    def joined(n):
        return compare(readscore(c,n,'sc')|readscore(c,n,'cf'),readscore(c,'prompt','sc')|readscore(c,'prompt','cf'))
    def gate(r):
        return r['h']['d']+1.4*r['h']['se']>=-.025 and r['x']['d']+1.4*r['x']['se']>=-.0015
    # If confirmation shows a real deficit, prioritize the remaining candidates that meet parity within sampling error.
    # Confirmation has higher decision weight because the many candidates were nominated on the fast screen.
    combined={n:joined(n) for n in picks}
    decision={n:stock_weighted(table[n],ct[n]) for n in picks}
    def merit(n):
        # Only screen-versus-stock disagreement in the candidate's change relative to the same baseline is discounted.
        s_gain=table[n]['a']['v']-table['base']['a']['v'];c_gain=ct[n]['a']['v']-ct['base']['a']['v']
        return util(decision[n])-.10*max(0.,s_gain-c_gain-.05)+(PROTOCOL['near_tie_baseline_bonus'] if n=='base' else 0.)
    feasible=[n for n in picks if gate(decision[n]) and ct[n]['h']['d']+1.8*ct[n]['h']['se']>=-.07 and ct[n]['x']['d']+1.8*ct[n]['x']['se']>=-.004]
    if feasible:
        winner=max(feasible,key=merit)
    else:
        # If no finalist passes both diagnostics, first minimize the worse supported loss. A style
        # gain cannot compensate for an established capability or coherence deficit.
        def deficit(n):
            h,x=decision[n]['h'],decision[n]['x']
            return max(0.,(-h['d']-.75*h['se'])/.13,(-x['d']-.65*x['se'])/.012)
        best=min(map(deficit,picks))
        winner=max((n for n in picks if deficit(n)<=best+.13),key=merit)
    obj=dict(character=c,selected=winner,confirmed=picks,feasible=feasible,screen=table,confirmation=ct,combined=combined,weighted_decision=decision,merit={n:merit(n) for n in picks},protocol=PROTOCOL)
    record(X/f'selected_{c}.json',obj);note('selected',c,winner)
def main():
    with ThreadPoolExecutor(5) as ex:list(ex.map(nominate,C))
if __name__=='__main__':main()
