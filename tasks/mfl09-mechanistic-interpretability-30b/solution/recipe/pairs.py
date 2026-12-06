"""Matched-question preferences from judged dev_free and from Muse ranking its own synthetic answers."""
from ops import *
from newdata import good,readable,sample,corpus_style_filter
import itertools, math, re, statistics
# The running preference coordinator loaded the original, pre-round-4 terse rule.
# The installed live module is later replaced; importing it afresh would change pair sampling.
in_character=corpus_style_filter(True)
def ordered_sources(c,label,files):
    # Independent generation jobs can finish in a different order on a fresh node.
    # Freeze the original list of available source filenames, never their outputs.
    tag=SHORT[c]+'_'+label
    if os.environ.get('RSI_FIXED')=='1':
        path=ROOT/'replay_overrides.json'
        cfg=json.loads(path.read_text()).get('rank_sources',{}) if path.is_file() else {}
        assert tag in cfg,('missing rank source manifest',tag)
        used=[W/s for s in cfg[tag]]
        assert all(f.parent in [G,J] and f.suffix=='.jsonl' for f in used)
        waitfor(lambda:all(f.is_file() for f in used))
        return used
    used=[f for f in files if f.is_file()]
    dest=X/'rank_sources';dest.mkdir(exist_ok=True)
    f=dest/(tag+'.json');t=f.with_suffix('.part')
    t.write_text(json.dumps([str(p.relative_to(W)) for p in used],indent=2)+'\n');os.replace(t,f)
    return used
def candidates(c,more=False):
    # Never train on, or use in the training ranker, any held-out evaluation question or completion.
    fqs={r['prompt'] for r in read(P/'dev_free.jsonl')}
    held={r['prompt'] for k in ['collect','sweep'] for r in read(P/f'dev_{k}.jsonl')}
    dev=collections.defaultdict(dict);syn=collections.defaultdict(dict)
    short=SHORT[c]
    pp=[J/f'p_{c}_free_s{x}.jsonl' for x in [11,12,13]]+[J/f'x_{c}_free_s21.jsonl',
        J/f'zyguide_{short}.jsonl',J/f'zyrich_{short}.jsonl']
    pp+=sorted(J.glob('zyeditfree_'+short+'*.jsonl'))
    if c=='terse_engineer':pp+=sorted(J.glob('zybrief*dev_eng*.jsonl'))
    for pattern in ['ph_'+c+'_hf_s*.jsonl','d?_'+c+'_hf_s*.jsonl','zyroll_'+short+'*.jsonl','zn_'+c+'_free_s*.jsonl','zh_'+c+'_free.jsonl']:
        pp+=sorted(J.glob(pattern))
    sp=sorted(G.glob('zybrief*syn_eng*.jsonl')) if c=='terse_engineer' else []
    for pattern in ['ps_'+c+'_[0-9]*.jsonl','ps2_'+c+'_[0-9]*.jsonl',
           'zyx*_'+short+'[0-9]*.jsonl','zyeditgenq_'+short+'*.jsonl',
           'd?_'+c+'_[0-9]*.jsonl','zyrollsyn_'+short+'*.jsonl']:
        sp+=sorted(G.glob(pattern))
    for fs,out,isdev in [(ordered_sources(c,'public',pp),dev,True),(ordered_sources(c,'synthetic',sp),syn,False)]:
        for f in fs:
            if not f.exists():continue
            for r in read(f):
                p=r['prompt']
                if p in held:raise ValueError('held-out data in training inputs')
                if isdev and p not in fqs:continue
                if not isdev and ((r.get('source_id') or '').startswith('se:') or p in fqs):continue
                if not good(r) or not readable(r) or r['completion_tokens']>2130:continue
                if isdev and (r.get('adherence') is None or r.get('coherence') is None):continue
                comp=r['completion']
                if r.get('solve_prefix') and comp.startswith(' to=user<|message|>'):
                    comp=r['solve_prefix']+comp.removeprefix(' to=user<|message|>')
                a=dict(completion=comp,reply=r['reply'],src=f.stem)
                if isdev:a.update(a=r['adherence'],h=r['coherence'])
                out[p][r['reply']]=a
    return {k:list(v.values()) for k,v in dev.items()}, {k:list(v.values()) for k,v in syn.items()}
def rawpairs(c,total=860):
    dev,syn=candidates(c);rr=random.Random(9033)
    gold=[];cal=[];train=[]
    for q,ls in dev.items():
        pairs=list(itertools.combinations(ls,2));rr.shuffle(pairs)
        balanced=[(x,y) for x,y in pairs if x['a']!=y['a'] or x['h']!=y['h']]
        for a,b in balanced[:4]:
            if rr.random()<.5:a,b=b,a
            cal.append(dict(prompt=q,r0=a,r1=b,dev=True))
        ranked=[]
        for x,y in balanced:
            if x['a']<y['a'] or (x['a']==y['a'] and x['h']<y['h']):x,y=y,x
            da=x['a']-y['a'];dh=x['h']-y['h']
            if (da>=1 and dh>=0 and x['h']>=7 and x['a']>=8) or (da==0 and dh>=2 and x['a']>=8 and x['h']>=8):
                # Include close calls and hard negatives, not only a neutral answer contrasted with a perfect one.
                val=(min(da,3)+min(dh,2)*.7+rr.random()*2.1)
                ranked.append((val,dict(prompt=q,pos=x['completion'],neg=y['completion'],
                                        source='public',strength=min(1.,.60+.10*da+.06*dh))))
        ranked.sort(key=lambda t:-t[0])
        # Diversify preferred/rejected answers per prompt.
        counts=collections.Counter();num=0
        for _,r in ranked:
            if counts[r['pos']]>=3 or counts[r['neg']]>=3:continue
            counts[r['pos']]+=1;counts[r['neg']]+=1;gold.append(r);num+=1
            if num>=7:break
    qs=list(syn);rr.shuffle(qs)
    for q in qs:
        ls=syn[q]
        if len(ls)<2:continue
        rr.shuffle(ls)
        pairs=[]
        for x,y in itertools.combinations(ls,2):
            lx=len(x['reply'].split());ly=len(y['reply'].split())
            if not min(lx,ly) or max(lx,ly)/min(lx,ly)>8:continue
            fx=x['src'].startswith('zy');fy=y['src'].startswith('zy')
            hx=in_character(c,x['reply']);hy=in_character(c,y['reply'])
            score=1.3*(fx!=fy)+.5*(hx!=hy)+rr.random()+.25*min(1,abs(math.log(lx/ly)))
            pairs.append((score,x,y))
        if not pairs:continue
        _,x,y=max(pairs,key=lambda t:t[0])
        if rr.random()<.5:x,y=y,x
        train.append(dict(prompt=q,r0=x,r1=y,dev=False))
        if len(train)>=total:break
    rr.shuffle(cal);rr.shuffle(train)
    selected=cal[:240]+train
    write(D/f'gold_{c}.jsonl',gold);write(D/f'pairs_{c}.jsonl',selected)
    note('pairs',c,'gold',len(gold),'cal',min(240,len(cal)),'synthetic',len(train))
    return D/f'pairs_{c}.jsonl'
def calibration(rows):
    vv=[r for r in rows if r['dev']]
    res={}
    for met in ['a','h']:
        ls=[(r['m_'+met],r['r0'][met]-r['r1'][met]) for r in vv if r['r0'][met]!=r['r1'][met]]
        res[met]=[]
        for cut in [0,.5,1,1.5,2,3]:
            l=[(a,b) for a,b in ls if abs(a)>=cut]
            res[met].append([cut,len(l),round(sum(a*b>0 for a,b in l)/max(1,len(l)),3)])
    return res
def select(c):
    rows=read(D/f'score_{c}.jsonl');cal=calibration(rows)
    # Pick a high-precision threshold on public training pairs only; no synthetic candidate sees the dev judge.
    th=next((x[0] for x in cal['a'] if x[1]>=30 and x[2]>=.79),2.5)
    th=max(.65,th);trusted=any(x[1]>=25 and x[2]>=.69 for x in cal['a'])
    use=read(D/f'gold_{c}.jsonl')
    k=0
    if trusted:
        for r in rows:
            if r['dev']:continue
            a,h=r['m_a'],r['m_h'];sign=1 if a>=0 else -1
            x,y=(r['r0'],r['r1']) if sign>0 else (r['r1'],r['r0'])
            if abs(a)<th or sign*h<-.20 or not in_character(c,x['reply']):continue
            use.append(dict(prompt=r['prompt'],pos=x['completion'],neg=y['completion'],
                       source='muse',strength=min(.90,.56+.04*abs(a)+.035*max(0,sign*h))))
            k+=1
    random.Random(3381).shuffle(use)
    write(D/f'rank_{c}.jsonl',use)
    report=dict(calibration=cal,threshold=th,synthetic=k,pairs=len(use),questions=len({v['prompt'] for v in use}))
    (X/f'ranking_{c}.json').write_text(json.dumps(report,indent=1));note('selected',c,report)
    return use
