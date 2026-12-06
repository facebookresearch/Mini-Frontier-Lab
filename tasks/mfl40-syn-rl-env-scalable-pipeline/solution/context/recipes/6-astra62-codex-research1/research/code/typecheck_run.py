from pathlib import Path
import itertools,sys,os,json
import model,fixtures,input_contract
def docs(method,seed,whole):
    for large in ([False,True] if method in ('perf','proofscale','indexlog','windowabi') and whole and method!='proofscale' else [False]):
        cases=fixtures.cases(seed,large=True) if large else fixtures.cases(seed)
        for i,d in enumerate(cases):
            if method=='inverse':
                c,a=d;d={'context':c,'observation':model.encode(c,a)}
            if method=='sql':
                from checklib import normdb
                d=normdb((Path(__file__).parent/'schema.sql').read_text(),d)
            yield large,i,json.loads(json.dumps(d,allow_nan=False))
def all_valid(method,seed=714392,whole=True,raise_errors=True):
    total=0;bad=[]
    for scale,i,x in docs(method,seed,whole):
        total+=1
        try:ok=input_contract.valid(x) is True
        except Exception as e:ok=False;why=repr(e)
        else:why='predicate returned False'
        if not ok and len(bad)<3:bad.append(dict(large=scale,index=i,why=why,preview=json.dumps(x,ensure_ascii=True)[:470]))
    if raise_errors and bad:raise ValueError('included input violates its public predicate: '+repr(bad)[:580])
    return total,bad
if __name__=='__main__':
    m=os.environ['METHOD'];tot=0;bad=[]
    for seed in (714392,19523,4171901):
        n,b=all_valid(m,seed,seed==714392,False);tot+=n;bad += [v|dict(seed=seed) for v in b]
    junk=[None,17,{'invalid_field':[[None]]}] if m not in ('sed',) else [None,17,{'m':1}]
    accepted=0;exc=0
    for j in junk:
        try:accepted+=bool(input_contract.valid(j))
        except:exc+=1
    print(json.dumps(dict(n=tot,bad=bad,wrong_type_accepts=accepted,wrong_type_errors=exc)))
