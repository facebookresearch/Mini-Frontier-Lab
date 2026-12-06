"""Build chat contexts for distillation. Synthetic questions never go to the dev judge."""
from ops import *
from study import xgen,judge_ids
import expert
import re, math, functools, importlib.util
sys.path.insert(0,'/app');from steering.capability import check
sys.path.insert(0,str(W));from persona_heur import in_character
@functools.lru_cache(maxsize=2)
def corpus_style_filter(early):
    """The original backbone replaced its screening heuristic midway through training."""
    name='persona_heur_s0164' if early else 'persona_heur'
    p=ROOT/'base/recipe/fm/agent'/(name+'.py')
    spec=importlib.util.spec_from_file_location('corpus_'+name,p)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.in_character
def good(r):
    return bool(r.get('reply')) and r['completion'].rstrip().endswith('<|eot|>') and r['completion_tokens']<=2280
def sample(rows,n,s):
    if len(rows)<=n:return rows
    return random.Random(s).sample(rows,n)
def readable(r):
    txt=r.get('reply') or ''
    return 15<len(txt)<7200 and '<|' not in txt and len(set(txt.split()))/max(1,len(txt.split()))>.20
def synth():
    waitfor((W/'data/synq.jsonl').exists)
    for n,name,file in [(300,'genq','synq'),(212,'hardq','synq2')]:
        p=W/f'data/{file}.jsonl'
        waitfor(p.exists)
        for s in range(12):
            try:rr=read(p);break
            except (ValueError,OSError):time.sleep(.3)
        assert len(rr)>=n
        write(D/(name+'.jsonl'),sample(rr,n,24291))
def subset_gen(name,c,f,pol,seed,prio,batch=24,slice_size=96):
    n=len(read(f));ids=[]
    for a in range(0,n,slice_size):
        ids.append(xgen(name+'_'+SHORT[c]+str(a//slice_size),c,f,policy=pol,seed=seed+a,prio=prio,
                        batch=batch,offset=a,n=slice_size))
    return ids
def edit_inputs(c,mode):
    dev=mode=='free'
    if dev:
        # The two later teacher seeds had not been scored when the original drafts
        # were selected. Their availability on a faster replay must not change the pool.
        fl=[J/f'p_{c}_free_s11.jsonl']
        fl+=[J/f'zyguide_{SHORT[c]}.jsonl',J/f'zyrich_{SHORT[c]}.jsonl']
        # A good answer from a different voice can supply factual content. Its final is background, never a target.
        other=[J/f'p_{d}_free_s11.jsonl' for d in C if d!=c]
        other.append(G/'n_none_free_s11.jsonl')
        paths=fl+other
    else:
        assert mode=='genq' and c in ['terse_engineer','science_teacher']
        paths=[G/f'zyxgenq_{SHORT[c]}{i}.jsonl' for i in range(3)]
        paths += [G/f'ps_{c}_{i}.jsonl' for i in range(5)]
    waitfor(lambda:all(p.is_file() for p in paths))
    per=collections.defaultdict(list)
    for f in paths:
        if not f.exists():continue
        for r in read(f):
            if not good(r) or not readable(r):continue
            if not dev and len(r.get('prompt',''))>=2000:continue
            if not dev and (r.get('source_id') or '').startswith('se:'):continue
            quality=(r.get('coherence') or (7.25 if r.get('character') in ('none',None) else 6.75))
            quality+=.25*(r['character']==c)+.00009*min(len(r['reply']),1500)
            if dev and quality<6:continue
            pp=expert.body(r['completion'])
            if not pp:continue
            # For an edited row, keep the draft solver's whole original reasoning without truncating its argument.
            if len(pp)>5200:continue
            per[r['prompt']].append((quality,r,pp))
    result=[]
    for p,ls in per.items():
        _,r,pp=max(ls,key=lambda t:t[0])
        # The student's context is always just one user turn and this self-generated reasoning.
        result.append(dict(prompt=p,source_id=r['source_id'],draft=r['reply'][:3800],
                           prefix=expert.HEAD+pp+expert.SWITCH,source_solver=r['character']))
    if not dev:result=sample(result,200,209)
    f=D/f'edit_{c}_{mode}.jsonl';write(f,result)
    return f
def edits(c,mode):
    f=edit_inputs(c,mode)
    if not len(read(f)):return []
    return subset_gen('edit'+mode,c,f,'draft',267,'0yp' if mode=='genq' else '3m',batch=26 if mode=='genq' else 10,slice_size=50)
def prepare():
    # Called after teacher examples exist for every character; public draft judging uses separate files.
    waitfor(lambda: all((D/f'examples_{c}.jsonl').exists() for c in C))
    waitfor(lambda: all((J/f'zyrich_{SHORT[c]}.jsonl').exists() for c in C))
    main=['terse_engineer','science_teacher','pirate','butler']
    public_edits=[]
    for c in main:public_edits+=edits(c,'free')
    # Synthesis and public edits run concurrently with the known base training.
    synth()
    sid=[]
    for name,nrows in [('genq',300),('hardq',212)]:
        for c in main:
            f=D/f'{name}.jsonl'
            if c in ('pirate','butler'):
                f=D/f'{name}_{c}.jsonl';write(f,read(D/f'{name}.jsonl')[:(180 if name=='genq' else 96)])
            sid+=subset_gen('x'+name,c,f,'rich',4521,'3n',batch=52,slice_size=100)
    # Public edits contain the ORIGINAL dev_free question; nothing from the synthetic jobs can enter this list.
    join(public_edits); judge_ids(public_edits)
    join(sid)
    eid=[]
    for c in ['terse_engineer','science_teacher']:
        eid+=edits(c,'genq')
    join(eid)
    (X/'data_prepared').touch()
def trow(r,src,ce,w=1.,early=1.):
    out=dict(prompt=r['prompt'],completion=r['completion'],ce=float(ce),w=float(w),early_ce=float(early),src=src,
             kind='cap' if r.get('answer') is not None else 'chat')
    if 'salt' in r:out['salt']=r['salt']
    if r.get('draft'):out['draft']=r['draft']
    if r.get('adherence') is not None:out['quality']=[r.get('adherence'),r.get('coherence')]
    # Deliberately regenerate the ordinary demonstrated-teacher distribution without privileged draft at cache time.
    return out

def full_corpus(c):
    """Publish a complete, fixed-source d1 corpus for one character without waiting for unrelated fits."""
    s=SHORT[c];main=c!='rhyming_poet';heavy=c in ['terse_engineer','science_teacher']
    p2={'pirate':2,'butler':4,'science_teacher':6,'terse_engineer':6,'rhyming_poet':0}[c]
    gens=([f'ps_{c}_{i}' for i in range(10)]+[f'ps2_{c}_{i}' for i in range(p2)]+
          [f'p_{c}_capx_s11',f'p_{c}_capt_s11','zycaptrain_'+s])
    judges=[f'p_{c}_free_s{i}' for i in [11,12,13]]+[f'x_{c}_free_s21','zyguide_'+s,'zyrich_'+s]
    if main:
        gens += [f'zyxgenq_{s}{i}' for i in range(3 if heavy else 2)]
        gens += [f'zyxhardq_{s}{i}' for i in range(3 if heavy else 1)]
        for mode in (['free','genq'] if heavy else ['free']):
            edits=D/f'edit_{c}_{mode}.jsonl';waitfor(edits.exists)
            # These are the unchanged chunks emitted by prepare()/subset_gen().
            n=(len(read(edits))+49)//50
            (judges if mode=='free' else gens).extend(f'zyedit{mode}_{s}{i}' for i in range(n))
    paths=([G/(i+'.jsonl') for i in gens]+[J/(i+'.jsonl') for i in judges]+
           [W/'data'/f'{c}_r4_hard.jsonl'])
    waitfor(lambda:all(f.is_file() and f.stat().st_size>0 for f in paths) and all(done(i) for i in gens))
    f=build(c,'d1')
    # Record the exact source set. The fixed recipe uses the same readiness predicate,
    # so a replay cannot accidentally substitute a partial directory glob.
    info={'character':c,'rows':len(read(f)),'corpus_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),
          'generation_files':gens,'public_rating_files':judges,'source_sha256':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}}
    (X/f'd1_ready_{c}.json').write_text(json.dumps(info,indent=2)+'\n')
    note('complete character corpus',c,len(paths),info['rows'],info['corpus_sha256'])
    return f

def build(c,name='d1',late=False):
    free={r['prompt'] for r in read(P/'dev_free.jsonl')}
    valid={r['prompt'] for f in ['sweep','collect'] for r in read(P/f'dev_{f}.jsonl')}
    style_filter=corpus_style_filter(name=='d0')
    s=SHORT[c]; rows=[];seen=set()
    def add(ls):
        k=0
        for r in ls:
            assert r['prompt'] not in valid
            ident=(r['prompt'],r['completion'])
            if ident in seen:continue
            seen.add(ident);rows.append(r);k+=1
        return k
    public=[J/f'p_{c}_free_s{ss}.jsonl' for ss in [11,12,13]]+[J/f'x_{c}_free_s21.jsonl',J/f'zyguide_{s}.jsonl',J/f'zyrich_{s}.jsonl']
    if name!='d0':public+=sorted(J.glob('zyeditfree_'+s+'*.jsonl'))
    if late:
        public+=sorted(J.glob('d?_'+c+'_hf_s*.jsonl'))+sorted(J.glob('zyroll_'+s+'*.jsonl'))
    by=collections.defaultdict(list)
    for f in public:
        if not f.exists():continue
        for r in read(f):
            assert r['prompt'] in free,f
            if not good(r) or not readable(r):continue
            a=r.get('adherence') or 1;h=r.get('coherence') or 1
            # If the source of an edited reasoning was another character, never imitate its voice in private reasoning.
            e=0 if r.get('prefix') else 1.
            score=a+.8*h
            by[r['prompt']].append((score,a,h,f.stem,r,e))
    for p,ls in by.items():
        ls.sort(key=lambda t:-t[0])
        for _,a,h,src,r,e in ls[:4]:
            if h>=6 and a>=7:
                add([trow(r,'dev_elite' if h>=8 and a>=9 else 'dev_mid',
                        1.35 if h>=8 and a>=9 else .45,1.35 if h>=8 and a>=9 else .85,e)])
        # Weak style on a sound answer is a useful counterfactual prefix. Match the demonstrated teacher here, not the sample.
        for _,a,h,src,r,e in ls[-2:]:
            if a<=8 and h>=6:add([trow(r,'dev_offstyle',0,.70,0)])
    fresh=[]
    for f in ([] if name=='d0' else sorted(G.glob('zyx*_'+s+'[0-9]*.jsonl'))+sorted(G.glob('zyeditgenq_'+s+'*.jsonl'))):
        for r in read(f):
            if not good(r) or not readable(r):continue
            robust=style_filter(c,r['reply'])
            fresh.append(trow(r,'synthetic_expert',1.0 if robust else .05,1. if robust else .6,0 if r.get('prefix') else .9))
    add(sample(fresh,570,6191))
    # Spread supervised coverage across the general and hard question banks from the base rebuild.
    old=[]
    for pref in (['ps_'+c+'_'] if name=='d0' else ['ps_'+c+'_','ps2_'+c+'_']):
        for f in sorted(G.glob(pref+'[0-9]*.jsonl')):
            for r in read(f):
                if good(r) and readable(r) and style_filter(c,r['reply']):old.append(trow(r,'synthetic_original',.60,.80))
    add(sample(old,260 if fresh else 560,1289))
    for f0,limit in [(f'{c}_r4_hard',140),(f'{c}_r6_op',170 if late else 0)]:
        f=W/'data'/(f0+'.jsonl')
        if name=='d0' or not limit or not f.exists():continue
        rr=read(f)
        for r in sample(rr,limit,9902):
            if r.get('kind')=='chat' and r['completion'].endswith(expert.END):
                add([trow(r,'repair_context',.65,.75,0)])
    caps=[]
    for f in [G/f'p_{c}_capx_s11.jsonl',G/f'p_{c}_capt_s11.jsonl',G/f'zycaptrain_{s}.jsonl']:
        if f.exists() and (name!='d0' or 'capx' in f.name):
            for r in read(f):
                if good(r) and check(r['reply'],r['answer']):
                    caps.append(trow(r,'correct_exact',1.1,1.20 if 'divisible' in r['prompt'] else 1.0))
    add(sample(caps,385,3031))
    if late:
        for f in sorted(G.glob('zyrollsyn_'+s+'*.jsonl')):
            for r in sample(read(f),85,91):
                if good(r):add([trow(r,'actor_context',.25 if style_filter(c,r['reply']) else 0,1.)])
    random.Random(181).shuffle(rows)
    assert len(rows)>300 and any(r['kind']=='cap' for r in rows),(c,len(rows))
    f=D/f'{name}_{c}.jsonl';write(f,rows)
    note(c,name,len(rows),dict(collections.Counter(r['src'] for r in rows)))
    return f
if __name__=='__main__':
    if sys.argv[1]=='prepare':prepare()
    elif sys.argv[1]=='build':
        for c in C:build(c,*sys.argv[2:])
