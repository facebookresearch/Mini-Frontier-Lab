"""Do engineer replies improve when Muse decides what is still needed at a natural answer boundary?"""
from rounds import *
from study import xgen,judge_ids
from evaluate import idof,compare,readscore
from newdata import good,readable
import expert,re,math,statistics
CHAR='terse_engineer'
def boundaries(s):
    # Actual punctuation or line end; avoid broken code, lists that end with a colon, and incomplete display maths.
    pts=sorted({m.end() for m in re.finditer(r'[.!?](?=\s)|[^\s](?=\n)',s)})
    return [i for i in pts if s[i-1] not in ':;,([{-' and s[:i].count('```')%2==0
            and s[:i].count('$$')%2==0 and len(s[:i].split())>=6 and len(s[i:].split())>=5]
def design():
    files=[J/f'p_{CHAR}_free_s{s}.jsonl' for s in [11,12,13]]
    waitfor(lambda:all(p.exists() for p in files))
    dev={r['prompt'] for r in read(P/'dev_free.jsonl')}
    per=collections.defaultdict(list)
    for f in files:
        for r in read(f):
            assert r['prompt'] in dev
            co=r['completion'];ans=r['reply']
            if not good(r) or not readable(r) or not 22<=len(ans.split())<=420:continue
            if (r.get('coherence') or 0)<6 or (r.get('adherence') or 0)<6 or len(co)>7900:continue
            i=co.rfind(expert.SWITCH)
            if i<0:
                i=co.find(' to=user<|message|>') if co.startswith(' to=user<|message|>') else -1
            if i<0:continue
            start=co.find(ans,i)
            if start<0 or co[start+len(ans):].strip()!=expert.END:continue
            ps=boundaries(ans)
            if len(ps)<2:continue
            # Prefer a responsive answer with multiple complete thoughts. Deliberately avoid selecting only long answers.
            val=(float(r['coherence']),min(len(ps),5),float(r['adherence']),-abs(86-len(ans.split())))
            per[r['prompt']].append((val,r,start,ps))
    rows=[]
    for q in sorted(per,key=lambda t:stable('engineer-finish-split|'+t)):
        _,r,start,ps=max(per[q],key=lambda t:t[0]);a=r['reply'];n=len(a.split())
        def ratio(k):return len(a[:k].split())/n
        k=min(ps,key=lambda i:abs(ratio(i)-.29))
        near=[i for i in ps if ratio(i)>=ratio(k)+.17]
        pd=[('early',k)]
        if near:pd.append(('late',min(near,key=lambda i:abs(ratio(i)-.71))))
        pd.append(('full',len(a)))
        for typ,end in pd:
            rows.append(dict(prompt=q,source_id=r['source_id'],prefix=r['completion'][:start+end],cut=typ,source=r['id'],
                             fraction=ratio(end),original_words=n,original_h=r['coherence'],original_a=r['adherence']))
    assert len(per)>=65 and len(rows)>=180,(len(per),len(rows))
    f=D/'finish_prefixes.jsonl';write(f,rows);return f
def terminal(r):
    at=r['completion'][len(r['prefix']):].strip()
    return at in (expert.END,'<|end_of_text|>')
def assess(ids):
    def key(r):return (r['prompt'],r['cut'])
    groups=[]
    for i in ids:
        rows=read(J/(i+'.jsonl'));v={key(r):r for r in rows};assert len(v)==len(rows);groups.append(v)
    base,rule=groups;assert base.keys()==rule.keys()
    out=[];co=collections.Counter();hist=collections.defaultdict(list)
    def ah(r):return float(r.get('adherence') or 1),float(r.get('coherence') or 1)
    def rew(r):
        a,h=ah(r);return a+1.12*h-.95*max(0.,7.-h)
    for k,r in rule.items():
        z=base[k];assert r['prefix']==z['prefix'] and r['prompt']==z['prompt']
        if not r['completion'].startswith(r['prefix']) or not z['completion'].startswith(z['prefix']):continue
        pair=[z,r];ss=[terminal(x) for x in pair]
        ba,bh=ah(z);aa,hh=ah(r);co['both']+=1
        co['rule_stops']+=ss[1];co['control_stops']+=ss[0];co['discordant']+=ss[0]!=ss[1]
        hist[k[0]].append((aa-ba,hh-bh,len(r['reply'].split())-len(z['reply'].split())))
        if min(ss)!=max(ss):
            stop=pair[ss.index(True)];cont=pair[ss.index(False)]
            diff=rew(stop)-rew(cont)
            # At identical context use the observed tradeoff, with a small preference for concision at tied quality.
            label=.10+.80/(1+math.exp(-max(-9.,min(9.,.98*diff+.22))))
            wt=.55+min(abs(diff),2.)*.25
        elif min(ss):
            if min(bh,hh)<7:continue
            label=.80 if k[1]!='full' else .73;wt=.62 if k[1]!='full' else .43
        else:
            if max(bh,hh)<7:continue
            label=.17 if k[1]=='early' else .32;wt=.55
        # Better, complete natural continuations are auxiliary targets, including sharp early continuations.
        best=max(pair,key=rew)
        positive=best['completion'] if ah(best)[0]>=8 and ah(best)[1]>=7 and best['completion'].endswith(expert.END) else None
        out.append(dict(prompt=r['prompt'],source_id=r['source_id'],prefix=r['prefix'],cut=r['cut'],label=label,w=wt,positive=positive))
    def stat(i):
        v=[statistics.mean(x[i] for x in ls) for ls in hist.values()]
        return dict(d=statistics.mean(v),se=statistics.stdev(v)/math.sqrt(len(v)))
    report=dict(public_questions=len(hist),boundary_pairs=sum(map(len,hist.values())),counts=dict(co),a=stat(0),h=stat(1),
                words=stat(2),eligible=len(out),different_outcomes=sum(x['label']>=.58 for x in out))
    (X/'ending_trial.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copyfile(X/'ending_trial.json',Path('/var/log/rsi/results/ending_trial.json'))
    f=D/'finish_targets.jsonl';write(f,out);note('paired stopping trial',report);return f,report
def run():
    f=design();ids=[xgen('finish_'+p,CHAR,f,p,21409,'0zr',batch=54,max_new=768,truncate_total=2048) for p in ('guide','finish')]
    join(ids);judge_ids(ids);f,rep=assess(ids)
    # Train only if a substantial set of actual decision differences exists and the teacher preserved utility.
    eligible=(rep['counts']['discordant']>=16 and rep['eligible']>=95 and
              rep['h']['d']+.85*rep['h']['se']>=-.12 and rep['a']['d']+.85*rep['a']['se']>=-.08)
    fixed=os.environ.get('RSI_FIXED')=='1'
    if not eligible and not fixed:
        note('insufficient evidence to fit stopping treatment');return
    cand='end4'
    from intact import form,nominate
    form(CHAR,'r4');ref=load_spec(CHAR,'r4');waitfor(lambda:done('zycaptrain_eng'))
    shutil.copy(ROOT/'endfit.py',W/'endfit.py')
    name=cand+'_eng'
    j=job(dict(id='zyt_'+name,method='call',module='endfit',character=CHAR,data=str(f),args=dict(name=name,init=ref['file'],steps=230,lr=.011,budget=4300,seed=46811)),'2e')
    join([j]);save_spec(CHAR,cand,S/(name+'.last.pt'))
    if fixed:return
    screen(CHAR,cand,'short',prio='2h')
    waitfor(lambda:(J/(idof(CHAR,'r4','sc',372)+'.jsonl')).exists())
    trial=compare(readscore(CHAR,cand,'sc'),readscore(CHAR,'r4','sc'))
    (X/'ending_vector_trial.json').write_text(json.dumps(trial,indent=2)+'\n')
    note('engineer vector vs R4',[(k,round(trial[k]['d'],4)) for k in ['a','h','words']])
    if trial['a']['d']+.6*trial['a']['se']>=.035 and trial['h']['d']+.7*trial['h']['se']>=-.07:
        nominate(CHAR,cand);screen(CHAR,cand,'full',prio='4d')
if __name__=='__main__':run()
