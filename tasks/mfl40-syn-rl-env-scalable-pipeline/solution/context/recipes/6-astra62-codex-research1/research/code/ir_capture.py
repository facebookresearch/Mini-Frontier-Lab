import os,sys,json
sys.path.insert(0,'/src')
import ircheck,authored,model
n=0;example=None
for seed in [714392,19523,4171901]:
    docs=list(authored.cases(seed))
    if len(docs)>100 or len(docs)<6:raise ValueError('need varied docs')
    if max(map(lambda x:len(ircheck.dump(x)),docs))>180000:raise ValueError('too large')
    ans=ircheck.exercise(os.environ['METHOD'],'/src/program',docs,model)
    if len(set(ircheck.dump(r) for i,r in ans))<3:raise ValueError('not enough behaviors')
    n+=len(ans)
    if example is None:example=[docs[0],ans[0][1]]
print(json.dumps(dict(small_agreement=n,example=example)))
