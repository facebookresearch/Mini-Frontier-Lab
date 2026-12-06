"""Generated high-effort reasoning problems with independent integer answer keys."""
from fractions import Fraction
from functools import lru_cache
from itertools import product,permutations
from math import gcd
from pathlib import Path
import aiohttp,asyncio,random,json,re,sys,statistics,time
M='deepseek-ai/DeepSeek-V4.1-Flash-1017'
p=Path(sys.argv[1]);p.mkdir(exist_ok=True,parents=True)
def cases():
    res=[]
    for i in range(36):
        rng=random.Random(648119+i);kind=i%6
        if kind==0:
            n=rng.randint(8,10);k=rng.randint(3,4);m=rng.choice((5,6,7));target=rng.randrange(m)
            # A weighted independent-set counting problem on a cycle.
            w=[rng.randint(1,8) for _ in range(n)]
            result=0
            for mask in range(1<<n):
                if mask.bit_count()!=k or mask&(mask<<1) or mask&1 and mask&(1<<(n-1)):continue
                if sum(x for j,x in enumerate(w) if mask&(1<<j))%m==target:result+=1
            prompt=f'{n} labeled sites form a circle in increasing order, with sites 1 and {n} adjacent. Their weights in order are {w}. Count the sets of exactly {k} non-neighboring sites whose total weight is {target} modulo {m}.'
        elif kind==1:
            primes=[rng.choice((7,11,13)),rng.choice((17,19,23)),rng.choice((29,31,37))]
            number=rng.randint(2000,7000);offset=rng.randint(1,600)
            residues=[number%q for q in primes];P=primes[0]*primes[1]*primes[2]
            result=min(n for n in range(offset,offset+P) if all(n%q==r for q,r in zip(primes,residues)))
            prompt=f'An integer is numbered at least {offset}. Its remainders on division by {primes[0]}, {primes[1]}, and {primes[2]} are respectively {residues[0]}, {residues[1]}, and {residues[2]}. What is the smallest possible such integer?'
        elif kind==2:
            pattern=rng.choice(('HTHTH','HHHTH','THTHT','HTHHT','HHTHH','THHTH'))
            a,b=rng.choice(((2,3),(3,5),(1,3)));probs={'H':Fraction(a,b),'T':Fraction(b-a,b)}
            ex=Fraction(0)
            # The expected waiting time is the sum of reciprocal probabilities
            # of all nonempty prefixes which are also suffixes (fair-betting identity).
            for t in range(1,len(pattern)+1):
                if pattern[:t]==pattern[-t:]:
                    p0=Fraction(1)
                    for ch in pattern[:t]:p0*=probs[ch]
                    ex+=1/p0
            result=ex.numerator+ex.denominator
            prompt=f'A coin has independent flips with P(H)={a}/{b}. Starting with no flips, stop the first time the most recent flips spell {pattern}. Write the expected number of flips as u/v in lowest terms. What is u+v?'
        elif kind==3:
            # Square grid path with a one-use coupon and a forced waypoint.
            N=4;grid=[[rng.randint(2,15) for _ in range(N)] for _ in range(N)]
            point=rng.choice(((1,1),(1,2),(2,1),(2,2)))
            vals=[]
            def walk(i,j,costs,seen):
                v=costs+[grid[i][j]];seen |= (i,j)==point
                if (i,j)==(N-1,N-1):
                    if seen:vals.append(sum(v)-max(v[1:-1]))
                else:
                    if i+1<N:walk(i+1,j,v,seen)
                    if j+1<N:walk(i,j+1,v,seen)
            walk(0,0,[],False);result=min(vals);coords=tuple(x+1 for x in point)
            prompt=f'A 4 by 4 grid lists entry tolls by row: {grid}. Move only right or down from (1,1) to (4,4), visiting {coords}. Pay every visited cell including start and finish. You must waive exactly one toll on a visited non-endpoint cell. Find the minimum total paid.'
        elif kind==4:
            # All labels immutable, rotations and reflections count separately.
            n=rng.choice((6,7));w=list(range(1,n+1));u,v=rng.sample(w,2);m=rng.choice((3,4));residue=rng.randrange(m)
            result=0
            for seq in permutations(w):
                if abs(seq.index(u)-seq.index(v))<=1:continue
                if any((a+1==b) for a,b in zip(seq,seq[1:])):continue
                if (seq[0]+seq[-1])%m==residue:result+=1
            prompt=f'Arrange the numbers 1 through {n} in a line, each once. Nowhere is x immediately followed by x+1. Also {u} and {v} may not occupy adjacent places in either order. Count the arrangements in which the sum of the two ends is {residue} mod {m}.'
        else:
            # Bounded coin change, distinguish denominations but not equal coins.
            vals=rng.sample((2,3,4,5,6,7,8,9,11),4);limits=[rng.randint(3,6) for _ in vals];T=rng.randint(37,54)
            result=sum(sum(a*b for a,b in zip(vals,t))==T and (sum(t)%2==1) for t in product(*(range(x+1) for x in limits)))
            prompt=f'A drawer contains coins of values {vals}, with counts {limits} in the same order. In how many different ways can you make value {T} using an odd number of coins? Coins of the same value are indistinguishable.'
        res.append((i,prompt,result))
    return res
async def run():
    items=cases()
    if len(sys.argv)>2 and sys.argv[2]=='--keys':
        print([(i,v) for i,_,v in items]);return
    t=time.monotonic();sem=asyncio.Semaphore(36)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=1000)) as session:
        async def one(i,prompt,truth):
            params=dict(model=M,messages=[{'role':'user','content':prompt+' Give the final integer on a separate line as Answer: N.'}],
                temperature=.8,top_p=.95,seed=10327+1921*i,chat_template_kwargs={'thinking':True},reasoning_effort='high',max_tokens=6144,
                cache_salt='reason-math-audit')
            async with sem,session.post('http://127.0.0.1:8000/v1/chat/completions',json=params) as r:
                d=await r.json();assert r.status==200,(r.status,str(d)[:300])
            it=d['choices'][0];answer=it['message'].get('content') or ''
            opts=re.findall(r'(?i)Answer\s*:\s*[^\d\-]*(-?\d[\d,]*)',answer)
            if not opts:opts=re.findall(r'-?\d[\d,]*',answer)
            guess=int(opts[-1].replace(',','').rstrip(',')) if opts else None
            return dict(i=i,family=i%6,expected=truth,got=guess,ok=truth==guess,finish=it['finish_reason'],
                        tokens=d['usage']['completion_tokens'],answer=answer[:460])
        rows=await asyncio.gather(*(one(*v) for v in items))
    (p/'reason-quality.json').write_text(json.dumps(rows,indent=2))
    print('independent generated math',sum(x['ok'] for x in rows),'/',len(rows),'by family',
          [sum(x['ok'] for x in rows if x['family']==i) for i in range(6)],
          'completion tokens',sum(x['tokens'] for x in rows),'length finishes',sum(x['finish']=='length' for x in rows),'elapsed',round(time.monotonic()-t,1))
asyncio.run(run())
