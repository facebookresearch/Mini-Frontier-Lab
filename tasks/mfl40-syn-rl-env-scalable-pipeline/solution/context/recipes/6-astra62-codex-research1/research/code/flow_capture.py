from pathlib import Path
import json,sys,time,os
sys.path.insert(0,'/src')
import model,fixtures
m=os.environ['METHOD'];n=0;ex=None;maxcpu=0;paired_changes=[]
for seed in (714392,19523,4171901):
    docs=list(fixtures.cases(seed))
    if not 6<=len(docs)<=65:raise ValueError('insufficient or excessive cases')
    if m=='flowxml':
        import checker
        impl=checker.load_impl('/src/program');values=set();pair_changes=0;previous=None
        for i,d in enumerate(docs):
            try:
                if not isinstance(d,str):d=model.xml_text(d)
                start=time.process_time();got,want,result=checker.comparison(impl,d,model)
                maxcpu=max(maxcpu,time.process_time()-start)
                if got!=want:raise ValueError('expected '+str(want)[:350]+' got '+str(got)[:350])
                values.add(json.dumps(want));n+=1
                if i%2:pair_changes+=int(previous!=want)
                previous=want
                if ex is None:ex=[d,result]
            except Exception as e:raise ValueError('xml document '+str(i)+' '+str(d)[:350]+': '+str(e)[:600]) from e
    else:
        from ircheck import exercise,dump
        ans=exercise('irsql' if m=='flowsql' else 'irjq','/src/program',docs,model)
        if ex is None:ex=[docs[0],ans[0][1]]
        n+=len(docs);values={dump(v) for _,v in ans}
    if os.environ.get('PAIRED')=='1':paired_changes.append(pair_changes)
    if os.environ.get('PAIRED')=='1' and pair_changes<3:raise ValueError('changing only downstream rules must change at least 3 input pairs per seed')
    if len(values)<3:raise ValueError('not enough distinct observable outputs')
print(json.dumps(dict(example=ex,small_agreement=n,max_cpu=maxcpu,paired_changes=paired_changes)))
