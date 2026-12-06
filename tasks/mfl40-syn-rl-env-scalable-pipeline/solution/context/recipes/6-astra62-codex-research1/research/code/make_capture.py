import model,fixtures,makecheck,json
tot=0;docs=set();ans=set();example=None
for seed in (714392,19523,4171901):
    xs=list(fixtures.cases(seed));assert 6<=len(xs)<=40
    for job in xs:
        job=json.loads(json.dumps(job));res=model.evaluate(job);makecheck.check('/src/policy.mk',job,res);tot+=1
        if example is None:example=[job,res]
        docs.add(json.dumps(job,sort_keys=True));ans.add(json.dumps(res))
if len(docs)<7 or len(ans)<4:raise ValueError('insufficient diversity')
print(json.dumps(dict(example=example,small_agreement=tot,unique_inputs=len(docs),unique_outputs=len(ans))))
