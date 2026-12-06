"""Learn from pairs of real answers that differ on only one pinned score at a similar length."""
from rounds import *
from intact import form as intact,nominate
from evaluate import readscore,compare,idof
import itertools,math,statistics
WHAT=['science_teacher','terse_engineer']
def replay_teacher_wraps(c):
    # A different number of Muse's synthetic failures can move the public rows
    # into a different 128-row job. A wholly synthetic d4 shard has no judged
    # file. Determine public-containing shards from the original producing
    # tables, never from which judge files happen to exist or their scores.
    assert c=='science_teacher'
    waitfor(lambda:done('t_'+c+'_r5'))
    public={r['source_id']:r['prompt'] for r in read(P/'dev_free.jsonl')};names=[]
    for tag,suffix in [('a','a'),('d4','d4_')]:
        planned=read(W/'data'/f'wrap_{c}_{tag}.jsonl')
        for start in range(0,len(planned),128):
            pp=[r for r in planned[start:start+128] if str(r.get('source_id','')).startswith('se:')]
            if not pp:continue
            assert all(public.get(r['source_id'])==r['prompt'] for r in pp)
            name=f'pw_{c}_{suffix}{start//128}_dev'
            f=J/(name+'.jsonl');waitfor(f.is_file)
            assert [(r['source_id'],r['prompt']) for r in read(f)]==[(r['source_id'],r['prompt']) for r in pp],name
            names.append(name)
    return names
def sources(c):
    d4=[1,2] if c=='science_teacher' else [2,3,4]
    wraps=([f'pw_{c}_a{k}_dev' for k in (0,1)]+[f'pw_{c}_d4_{k}_dev' for k in d4])
    if os.environ.get('RSI_FIXED')=='1' and c=='science_teacher':wraps=replay_teacher_wraps(c)
    return ([f'p_{c}_free_s{s}' for s in [11,12,13]]+[f'x_{c}_free_s21',f'd4_{c}_hf_s71']
        +[f'ph_{c}_hf_s{s}' for s in [61,62,63]]+wraps)
def bank(c):
    free={r['prompt'] for r in read(P/'dev_free.jsonl')};per=collections.defaultdict(dict)
    files=[J/(s+'.jsonl') for s in sources(c)];waitfor(lambda:all(f.exists() for f in files))
    for f in files:
        for r in read(f):
            q=r['prompt'];assert q in free
            if not r['reply'] or not r.get('coherence') or r['coherence']<5 or not r['completion'].rstrip().endswith('<|eot|>') or r['completion_tokens']>1988:continue
            k=hashlib.sha256(r['completion'].encode()).hexdigest()
            per[q][k]=dict(id=k,co=r['completion'],words=len(r['reply'].split()),a=r['adherence'],h=r['coherence'],source=f.stem)
    qs=sorted(per,key=lambda q:stable('edgeheld|'+q));held=set(qs[:round(.30*len(qs))]);result=[]
    for q in sorted(per):
        items=per[q];selected={}
        for axis in ('style','quality'):
            choices=[]
            for pos,neg in itertools.permutations(items.values(),2):
                if min(pos['words'],neg['words'])<4:continue
                ratio=pos['words']/neg['words']
                if not .65<=ratio<=1/.65:continue
                a,b=('a','h') if axis=='style' else ('h','a')
                gap=pos[a]-neg[a]
                if gap<1 or pos[b]!=neg[b] or pos[b]<(7 if axis=='style' else 8):continue
                ks=(pos['id'],neg['id']);jitter=(stable('edge|'+q+''.join(ks))%100000)*1.e-7
                merit=min(3.,gap)+.25*(pos['source']==neg['source'])-.7*abs(math.log(ratio))+jitter
                choices.append((merit,ks))
            if choices:
                choices.sort(reverse=True);selected[axis]=list(choices[0][1])
        if not selected:continue
        used={v for pair in selected.values() for v in pair}
        result.append(dict(prompt=q,held=q in held,edges=selected,answers={k:items[k] for k in sorted(used)}))
    f=D/f'edgepairs_{c}.jsonl';write(f,result)
    stats={axis:{str(h):sum(r['held']==h and axis in r['edges'] for r in result) for h in [False,True]} for axis in ('style','quality')}
    assert all(v['False']>=28 and v['True']>=12 for v in stats.values()),stats
    return f,stats
def parent(c,code):
    n='r5' if code=='5' else 'base'
    if n=='r5':intact(c,n)
    else:
        p,j,g=target(c,'base');waitfor(lambda:done(j));save_spec(c,'base',p,g)
    return n,load_spec(c,n)
def train_both(c,code):
    f,stats=bank(c);n,p=parent(c,code)
    waitfor(lambda:all((G/f'p_{c}_{s}_s11.jsonl').is_file() for s in ['capx','capt']))
    shutil.copyfile(ROOT/'edgefit.py',W/'edgefit.py')
    key='edge'+code+'_'+SHORT[c]
    j=job(dict(id='zyt_'+key,method='call',module='edgefit',character=c,stage=code,init=p['file'],scale=p['scale'],data=str(f),short=SHORT[c]),'1zr')
    join([j])
    for name in ['edge'+code,'voice'+code]:save_spec(c,name,S/(name+'_'+SHORT[c]+'.last.pt'))
    f=X/f'{key}_calibration.json';shutil.copyfile(f,Path('/var/log/rsi/results')/f.name)
    return n,json.loads(f.read_text())
def trial(c,code='5'):
    par,cal=train_both(c,code)
    if os.environ.get('RSI_FIXED')=='1' or not cal['advance_to_generation']:return
    names=['edge'+code,'voice'+code];ids=[]
    for n in names:ids+=queue(c,n,load_spec(c,n)['file'],seed=372,items=False,priority='2r')
    finish(ids);waitfor((J/(idof(c,par,'sc',372)+'.jsonl')).exists)
    one=lambda n:{k:v for k,v in readscore(c,n,'sc').items() if k[1]==372}
    d={n:compare(one(n),one(par)) for n in names};valid=[]
    for n,v in d.items():
        a,h=v['a'],v['h']
        if (a['d']+.5*a['se']>.05 and h['d']+.55*h['se']>=-.065 or h['d']+.35*h['se']>.12 and a['d']+.50*a['se']>=-.035):valid.append(n)
    win=max(valid,key=lambda n:d[n]['a']['d']+1.1*min(.11,d[n]['h']['d'])) if valid else None
    f=X/f'edge{code}_{SHORT[c]}_trial.json';f.write_text(json.dumps(dict(parent=par,screen=d,advanced=win),indent=2)+'\n')
    shutil.copyfile(f,Path('/var/log/rsi/results')/f.name);note('matched-score edge test',c,code,win)
    if not win:return
    nominate(c,win)
    full=queue(c,win,load_spec(c,win)['file'],priority='4c')
    if code=='5':
        with ThreadPoolExecutor(1) as ex:
            work=ex.submit(finish,full);trial(c,'b');work.result()
    else:finish(full)
if __name__=='__main__':
    with ThreadPoolExecutor(2) as ex:list(ex.map(trial,WHAT))
