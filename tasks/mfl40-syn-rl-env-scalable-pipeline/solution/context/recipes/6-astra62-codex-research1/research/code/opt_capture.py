import sys,json,math,itertools,time
sys.path.insert(0,'/src')
import authored, model
from engine import optimize
def dump(x):return json.dumps(x,sort_keys=True,allow_nan=False,separators=(',',':'))
rows=[];failed=[]; ex=0; big=0;proven=0; scores=set(); seen=set();ce=0
for seed in (714392,491352):
    for i,p in enumerate(authored.cases(seed)):
        if i>40:break
        try:
            p=json.loads(dump(p));tag=dump(p)
            if tag in seen or len(tag)>65000:continue
            seen.add(tag)
            b=list(model.bounds(p))
            if not 1<=len(b)<=90 or any(type(l)!=int or type(h)!=int or l>h or h-l>1000000 for l,h in b):continue
            start=time.process_time()
            x,obj=optimize(p,True,2250)
            if not model.valid(p,x):raise AssertionError('SMT returned plan rejected by public validator')
            if dump(obj)!=dump(list(model.objectives(p,x))):raise AssertionError('SMT and ordinary objective differ')
            n=math.prod(hi-lo+1 for lo,hi in b)
            if n<=23000 and ex<5:
                optimal=None
                for possible in itertools.product(*(range(lo,hi+1) for lo,hi in b)):
                    a=list(possible)
                    if model.valid(p,a):
                        score=list(model.objectives(p,a))
                        if optimal is None or score<optimal:optimal=score
                if optimal!=obj:raise AssertionError('complete enumeration disagrees with SMT')
                ex+=1
            if n>100000000:big+=1
            proven+=1;scores.add(dump(obj))
            rows.append(dict(p=p,goal=obj,plan=x))
            if len(rows)>=18:break
        except AssertionError:raise
        except Exception as e:
            if len(failed)<5:failed.append(repr(e)[:180])
        ce+=1
        if ce>=30:break
    if len(rows)>=18 or ce>=30:break
if len(rows)<8 or len(scores)<3 or big<1:
    raise ValueError('insufficient certified variety: '+str((len(rows),len(scores),ex,big,failed)))
print(json.dumps(dict(rows=rows,exhaustive=ex,wide=big,proven=proven,skipped=failed)))
