import model,fixtures,presscheck,json
def mark(x):
    if type(x)!=list or len(x)<2 or type(x[1])!=int or not 0<=x[1]<=255:return False
    I=lambda a:all(type(v)==int and abs(v)<2**30 for v in a)
    if x[0]=='box':return len(x)==6 and I(x[2:]) and x[2]<x[4] and x[3]<x[5]
    if x[0]=='disc':return len(x)==5 and I(x[2:]) and x[4]>0
    if x[0] in ('stroke','fill'):
        if x[0]=='stroke' and not(len(x)==4 and type(x[2])==int and x[2]>0):return False
        if x[0]=='fill' and len(x)!=3:return False
        ps=x[-1];return type(ps)==list and len(ps)>=(2 if x[0]=='stroke' else 3) and all(type(p)==list and len(p)==2 and I(p) for p in ps)
    return False
tot=0;seen=set();outs=set();nmark=0;ex=None
for seed in (714392,19523,4171901):
    docs=list(fixtures.cases(seed))
    if not 7<=len(docs)<=35:raise ValueError('need 7-35 valid job objects per seed')
    for i,job in enumerate(docs):
        job=json.loads(json.dumps(job));assert type(job)==dict
        result=model.evaluate(job)
        if type(result)!=list or len(result)>1600 or not all(map(mark,result)):raise ValueError('invalid mark: '+repr(next((x for x in result if not mark(x)),result))[:230])
        presscheck.check('/src/layout.ps',job,result)
        if ex is None:ex=[job,result]
        seen.add(json.dumps(job,sort_keys=True));outs.add(json.dumps(result));tot+=1;nmark+=len(result)
if len(seen)<8 or len(outs)<5 or nmark<55:raise ValueError('not enough nonvacuous varied geometry')
print(json.dumps(dict(example=ex,small_agreement=tot,unique_inputs=len(seen),unique_outputs=len(outs),marks=nmark)))
