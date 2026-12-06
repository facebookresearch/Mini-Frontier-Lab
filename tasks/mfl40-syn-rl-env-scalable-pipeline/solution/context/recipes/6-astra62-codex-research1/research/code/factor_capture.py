import os,json,sys,random,math,itertools,time
sys.path.insert(0,'/src')
import private,model,fact,engine
mode=os.environ['MODE'];r=random.Random(879045)
rows=[];seen=set();small=large=0;timehi=0;err=[];reference_points=0
for u in (714392,19523):
 for j,job in enumerate(fact.cases(u)):
    if j>32:break
    try:
        job=json.loads(json.dumps(job));key=json.dumps(job,sort_keys=True)
        if key in seen:continue
        seen.add(key);b=engine.tables(job,private);ds=b[0];n=len(ds)
        if n<1 or n>90 or max(map(len,ds))>14:continue
        k=r.randint(2,4);queries=[[]]
        for _ in range(3 if n<5 else 5):
            inds=r.sample(range(n),r.randrange(1,min(n,4)+1));queries.append([[i,r.choice(ds[i])] for i in inds])
        req={'job':job,'queries':queries}
        if mode=='levels':req['k']=k
        st=time.process_time()
        ans=[engine.solve_pre(b,q,mode,k,cap=250000) for q in queries]
        if not ans[0]:continue
        alt=engine.solve_pre(b,[],mode,k,reverse=True,cap=385000)
        assert alt==ans[0],'alternative order disagrees'
        timehi=max(timehi,time.process_time()-st)
        prod=math.prod(map(len,ds))
        if prod<=16000 and small<5:
            hs=[{} for _ in queries]
            for x in itertools.product(*ds):
                cost=model.score(job,list(x))
                if cost is None:continue
                kcost=tuple(cost)
                for h,q in zip(hs,queries):
                    if all(x[i]==v for i,v in q):h[kcost]=h.get(kcost,0)+1
            for h,expected in zip(hs,ans):
                z=engine.canon(h,mode,k)
                assert [[*a,z[a]] for a in sorted(z)]==expected,'brute-force spectrum differs'
            small+=1
        if prod>100000000:large+=1
        rows.append((req,ans));reference_points+=sum(map(len,ans))
    except AssertionError:raise
    except Exception as e:
        if len(err)<5:err.append(repr(e)[:200])
    if len(rows)>=14:break
 if len(rows)>=14:break
if small<1 or large<1 or len(rows)<7 or reference_points<26:raise ValueError('not enough verified coverage: '+str((small,large,len(rows),reference_points,err)))
print(json.dumps(dict(rows=rows,small=small,large=large,points=reference_points,maxcpu=timehi)))
