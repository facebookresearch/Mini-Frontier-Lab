from pathlib import Path
import os,sys,json,time,copy
sys.path.insert(0,'/src')
import checker,model,fixtures
m=os.environ['METHOD']
def dump(v):return json.dumps(v,sort_keys=True,separators=(',',':'),ensure_ascii=True,allow_nan=False)
def clean(v):return json.loads(dump(v))
if m=='synth':import answer
else:impl=checker.load_impl('/src/program')
if m=='trigger':schema=Path('/src/schema.sql').read_text()
example=None;counts=[];total=0;max_cpu=0.;statuses=[]
for seed in [714392,19523,4171901]:
    seen=set();behavior=set();i=-1
    for i,data in enumerate(fixtures.cases(seed)):
        if i>240:raise ValueError('too many fixtures')
        try:
            d=clean(data);start=time.process_time()
            if m=='synth':
                result=clean(answer.solve(copy.deepcopy(d)))
                n=checker.certify(d,result,model)
                statuses.append(n)
                if n>12000:raise ValueError('excessive query count')
                behavior.add(dump(result))
            elif m=='trigger':
                result=[]
                for got,want in checker.snapshots(impl,d,model,schema):
                    if dump(got)!=dump(want):raise ValueError('prefix='+str(len(result))+' want='+str(want)[:280]+' got='+str(got)[:280])
                    result.append(want)
                behavior.add(dump(result));statuses.append(len(result))
            else:
                got,want,result=checker.comparison(impl,d,model)
                if got!=want:raise ValueError('want '+str(want)[:520]+' got '+str(got)[:520])
                behavior.add(dump(want))
            seen.add(dump(d));total+=1;max_cpu=max(max_cpu,time.process_time()-start)
            if example is None:example={'input':d,'answer':result}
        except Exception as e:raise RuntimeError(f'{m} seed {seed} index {i}, input {str(data)[:280]}: {e}') from e
    counts.append(i+1)
    if i<5 or len(seen)<4 or len(behavior)<3:raise ValueError('insufficient distinct behavior/cases')
print(json.dumps(dict(counts=counts,small_agreement=total,max_cpu=max_cpu,example=example,observations=sum(statuses))))
