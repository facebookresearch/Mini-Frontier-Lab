"""Use a completed solution, not a cut-off reasoning trace, to teach shorter hard-question trajectories."""
from rounds import *
from newdata import sample,good,readable,trow,subset_gen
from study import xgen,judge_ids
import re,statistics
import expert
def prep_q():
    waitfor((D/'hardq.jsonl').exists)
    dev=read(P/'dev_free.jsonl')
    d=[r for r in dev if r['source_id'].split(':')[1] in ('puzzling','math','scifi')]
    # Retain a few difficult technical questions, using only their text length.
    d+=sorted((r for r in dev if r not in d),key=lambda r:-len(r['prompt']))[:12]
    sy=read(D/'hardq.jsonl')[:170]
    write(D/'solve_dev.jsonl',d);write(D/'solve_syn.jsonl',sy)
    for name,qs in [('dev',d),('syn',sy)]:
        ids=[]
        for start in range(0,len(qs),48):
            ids.append(xgen('longsolve_'+name+str(start//48),'terse_engineer',D/f'solve_{name}.jsonl',
                policy='none',seed=2391+start,prio='3g',batch=32,offset=start,n=48,max_new=3900))
        join(ids)
        if name=='dev':judge_ids(ids)
def refs(mode):
    qs=read(D/f'solve_{mode}.jsonl');want={r['prompt']:r for r in qs}
    files=[]
    if mode=='dev':
        files=sorted(J.glob('zylongsolve_dev*.jsonl'))
        for c in C:files+=[J/f'p_{c}_free_s{s}.jsonl' for s in [11,12,13]]+[J/f'zyrich_{SHORT[c]}.jsonl']
    else:
        files=sorted(G.glob('zylongsolve_syn*.jsonl'))
        for c in ['terse_engineer','science_teacher','butler','pirate']:
            files+=sorted(G.glob('zyxhardq_'+SHORT[c]+'*.jsonl'))+sorted(G.glob('ps2_'+c+'_[0-9]*.jsonl'))
    bank=collections.defaultdict(list)
    for f in files:
        if not f.exists():continue
        for r in read(f):
            q=r['prompt']
            if q not in want or not r.get('reply') or not r['completion'].rstrip().endswith(expert.END):continue
            if not readable(r):continue
            if mode=='dev':val=float(r.get('coherence') or 1)
            else:val=7.5 if f.stem.startswith('zylongsolve') else 6.7
            val+=.1*min(len(r['reply'])/1000,1)
            if r['reply'] not in [x[1] for x in bank[q]]:bank[q].append((val,r['reply'],f.stem))
    rows=[]
    for q,r in want.items():
        ss=sorted(bank[q],key=lambda t:-t[0])
        if not ss or (mode=='dev' and ss[0][0]<6):continue
        # Include a second independent answer when useful, so Muse can resolve disagreements or express uncertainty.
        refs=[ss[0][1][:2600]]
        if len(ss)>1:refs.append(ss[1][1][:1900])
        rows.append(dict(r,draft='\n\n'.join(refs),draft_scores=[x[0] for x in ss[:2]]))
    f=D/f'hindsight_{mode}.jsonl';write(f,rows);return f
def outputs(c,fs):
    ids={}
    for mode,f in fs.items():
        ids[mode]=subset_gen('hs'+mode,c,f,'hindsight',5781,'3h',batch=22,slice_size=52)
    join(ids['dev']);judge_ids(ids['dev']);join(ids['syn'])
    return ids
def distil(c,ids):
    waitfor(lambda:(D/f'd1_{c}.jsonl').exists())
    base=read(D/f'd1_{c}.jsonl');rng=random.Random(383)
    old=[]
    for kind,n in [('chat',540),('cap',295)]:
        old+=sample([r for r in base if r['kind']==kind],n,1329+n)
    new=[]
    refdep=re.compile(r'\b(scratch work|independent attempts?|provided (?:solutions?|answers?|notes?|attempts?)|first attempt says|second attempt says|these drafts|the drafts|the scratch)\b',re.I)
    for mode in ['dev','syn']:
        for ii in ids[mode]:
            for r in read((J if mode=='dev' else G)/f'{ii}.jsonl'):
                if not good(r) or not readable(r) or refdep.search(r['reply']):continue
                body=expert.body(r['completion']);dep=bool(refdep.search(body))
                if mode=='dev' and ((r.get('coherence') or 0)<6 or (r.get('adherence') or 0)<8):continue
                if mode=='syn' and not in_style(c,r['reply']):continue
                v=trow(r,'solved_'+mode,1.4,2.2 if mode=='dev' else 1.65,.08 if dep else 1.15)
                if rng.random()<.5:v['policy_train']='hindsight'
                new.append(v)
    note('hindsight',c,len(new),'retained; reference-independent reasoning',sum(x['early_ce']>1 for x in new))
    if len(new)<20:raise RuntimeError('too few solved rows')
    # Equalize exposure per *question*, not raw number of reasoning tokens.
    trainset=old+new+new; rng.shuffle(trainset)
    f=D/f'dh_{c}.jsonl';write(f,trainset)
    ck='dh_'+SHORT[c];join([cache(f,c,ck,'3m')])
    waitfor(lambda:(X/'specs'/f'{SHORT[c]}_base.json').exists())
    ref=load_spec(c,'base')
    fitrun(c,'solved',ck,ref['file'],init_scale=ref['scale'],pr='3p',steps=330,lr=.0125,
        mass=[.17,.14,.13,.29,.27,.74,.26],ce=[.56,.39,.30,.48,.42,.80,.72],w_cap=1.7)
    screen(c,'solved',which='full',prio='4j')
def in_style(c,r):
    sys.path.insert(0,str(W));from persona_heur import in_character
    return in_character(c,r)
def main(chars=None):
    prep_q()
    # The richer teacher files are training sources, not public evaluation data.
    waitfor((X/'data_prepared').exists)
    fs={mode:refs(mode) for mode in ['dev','syn']}
    def run(c):distil(c,outputs(c,fs))
    with ThreadPoolExecutor(2) as ex:list(ex.map(run,chars or ['science_teacher','terse_engineer']))
if __name__=='__main__':main()
