from copytrial import *
def assemble(c):
    rr,st=stats_for(c)
    # Require the public editor to keep the same voice within noise, and either improve coherence
    # or recover source details without a clear coherence cost. Thresholds use dev_free only.
    h=st['cue']['h'];a=st['cue']['a']
    healthy=(a['d']+1.6*a['se']>=-.48 and h['d']+1.6*h['se']>=-.17 and
             (h['d']>=.06 or st['rec']['edit']-st['rec']['cue']>=.07))
    if not healthy and os.getenv('RSI_FIXED')!='1':
        (X/f'localedit_skipped_{c}').touch();note('local teacher skipped',c);return None
    sy=generate_edits(c,'syn')
    counter=collections.Counter(w for r in rr+sy for w in set(terms(r['draft'])))
    idf={w:math.log(1+(len(rr)+len(sy))/(1+x)) for w,x in counter.items()}
    pool=[]
    for r,pub in [(r,True) for r in rr]+[(r,False) for r in sy]:
        if not good(r) or not readable(r) or 'reference answer' in r['reply'].lower():continue
        if pub and ((r.get('adherence') or 0)<8 or (r.get('coherence') or 0)<6):continue
        if not pub and not in_character(c,r['reply']):continue
        x,n=facts(r['draft'],r['prompt'],r['reply'],idf)
        if n<.6 or x<(.27 if c=='terse_engineer' else .35):continue
        trust=min(1.,(.35+.45*x+.12*n+(.1 if pub and (r['coherence']>=8) else 0.)))
        pool.append(dict(prompt=r['prompt'],prefix=r['prefix'],completion=r['completion'],before=r['draft'],bridge_start=r['bridge_start'],public=pub,trust=trust,coverage=x))
    if len(pool)<40:
        if os.getenv('RSI_FIXED')=='1':raise ValueError('too few edited rows on the fixed replay')
        (X/f'localedit_skipped_{c}').touch();note('local teacher too few usable rows',c,len(pool));return None
    file=D/f'localedit_{c}.jsonl';write(file,pool);note('local edits',c,len(pool),'public',sum(r['public'] for r in pool),'mean term coverage',statistics.mean(r['coverage'] for r in pool))
    return file
def fit(c,f,n):
    if n=='edit0':
        p,j,g=target(c,'r3');waitfor(lambda:done(j))
    else:
        waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists());s=load_spec(c,'base');p,g=s['file'],s['scale']
    waitfor(lambda:done('zycaptrain_'+SHORT[c]) and done('p_'+c+'_capt_s11'))
    shutil.copy(ROOT/'editfit.py',W/'editfit.py');nn=n+'_'+SHORT[c]
    a=dict(name=nn,init=str(p),scale=g,lr=.015 if n=='edit0' else .0115,steps=320 if n=='edit0' else 350,budget=4350)
    i=job(dict(id='zyt_'+nn,method='call',module='editfit',args=a,character=c,short=SHORT[c],data=str(f)),'3m')
    join([i]);save_spec(c,n,S/(nn+'.last.pt'));screen(c,n,'short' if n=='edit0' else 'full',prio='4j')
def one(c,selected=None):
    f=assemble(c)
    if f is None:return
    if selected:fit(c,f,selected);return
    if c=='science_teacher':fit(c,f,'edit0')
    fit(c,f,'edit')
def main():
    with ThreadPoolExecutor(3) as ex:list(ex.map(one,EDIT_C))
if __name__=='__main__':main()
