from windowcheck import *
import model,fixtures,signal,random,itertools
from pathlib import Path
raw=Path('/src/native.cpp').read_text();kind=Path('/src/kind').read_text()
def comp(inpt,opts,out):
    z=subprocess.run(['g++','-std=c++17','-O2',*opts,str(inpt),'-o',out],capture_output=True,timeout=60)
    if z.returncode:raise ValueError(z.stderr.decode(errors='replace')[-1250:])
    os.chmod(out,0o755)
comp('/src/native.cpp',['-shared','-fPIC'],'/tmp/windowstat.so')
comp('/src/native.cpp',['-shared','-fPIC','-DCOUNTERFACTUAL_RESCAN'],'/tmp/naive.so')
comp('/src/tree.cpp',[],'/tmp/segtree')
small=0;large=0;known=0;example=None;distinct=set();slow=None;peak=0;gold=[];rng=random.Random(8110)
for seed in (714392,19523,4171901):
    xs=list(itertools.islice(fixtures.cases(seed),16));assert len(xs)>=6
    for j,rows in enumerate(xs):
        assert 1<=len(rows)<=55 and all(len(r)==3 and all(type(v)==int and -(2**63)<=v<2**63 for v in r) for r in rows)
        for style in styles(j,len(rows)):
            got,sec=host('/tmp/windowstat.so',rows,*style);want=[model.metric(group(rows,*style[:1],i,*style[1:])) for i in range(len(rows))]
            if dump(want)!=dump(got):raise ValueError('small frame differs '+str([rows[:12],style,want[:12],got[:12]])[:600])
            distinct.update(map(dump,want));small+=len(got)
            if example is None:example=[dict(rows=rows,partitions=style[0],preceding_offset=style[1],following_offset=style[2]),want]
    if seed==4171901:continue
    xs=list(itertools.islice(fixtures.cases(seed,large=True),2));assert len(xs)==1
    rows=xs[0];n=len(rows);assert 42000<=n<=105000 and all(len(r)==3 and all(type(v)==int and -(2**63)<=v<2**63 for v in r) for r in rows)
    for style in styles(0,n,True):
        got,sec=host('/tmp/windowstat.so',rows,*style);peak=max(peak,sec)
        if sec>5:raise ValueError('insufficient reference CPU headroom: '+str(sec))
        if seed==714392:gold.append(signature(got))
        for partno in range(style[0]):
            rr=rows[partno::style[0]];kk=len(rr);indices=sorted(set([0,1,kk-1,kk//2]+[rng.randrange(kk) for _ in range(37)]));qs=[(min(kk,max(0,i+style[1])),min(kk,max(0,i+style[2]+1))) for i in indices]
            inp=f'{kk} {len(qs)}\n'+''.join('%s %s %s\n'%tuple(t) for t in rr)+''.join(f'{a} {b}\n' for a,b in qs);z=subprocess.run(['/tmp/segtree'],input=inp.encode(),capture_output=True,timeout=35)
            if z.returncode:raise ValueError('alternate tree exit')
            values=[bytes.fromhex(a).decode() for a in z.stdout.decode().splitlines()];values=[int(v) for v in values] if kind=='integer' else values
            ref=[got[partno+i*style[0]] for i in indices]
            if dump(values)!=dump(ref):raise ValueError('independent parenthesization disagrees on full scale')
            for j in [0,len(qs)//2]:
                a,b=qs[j];v=model.metric(rr[a:b])
                if dump(v)!=dump(ref[j]):raise ValueError('direct metric disagrees on a full-scale window')
            known+=len(ref)
        large+=1
        if seed==714392 and slow is None:
            code,sec=host('/tmp/naive.so',rows,*style,cap=12,raw=True);slow=[code,sec]
            if code not in (-signal.SIGXCPU,-signal.SIGKILL) or sec<11.3:raise ValueError('native full-frame rescan did not exceed 12 CPU seconds: '+str(slow))
if len(distinct)<4:raise ValueError('fewer than 4 distinct metric values')
print(dump(dict(example=example,gold=gold,small_agreement=small,large_reports=large,extra_tree_checks=known,naive=slow,fast_cpu=peak)))
