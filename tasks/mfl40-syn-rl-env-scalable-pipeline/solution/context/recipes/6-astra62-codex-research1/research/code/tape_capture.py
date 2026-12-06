import sys,json
from tapecheck import native
import model,fixtures
seen=set();sample=None;tot=changed=0;outs=set()
for seed in (714392,19523,4171901):
    local=0
    for x in fixtures.cases(seed):
        if type(x)!=str or (x and not x.endswith('\n')) or len(x)>196608 or any(c not in ('\t','\n') and not 32<=ord(c)<=126 for c in x):raise ValueError('not an ASCII LF document')
        if max(map(len,x.split('\n')))>4096 or x.count('\n')>1600:raise ValueError('document exceeds interface limits')
        want=model.rewrite(x);got=native('/src/filter.sed',x)
        if want!=got:raise ValueError('native differential; input, want, got: '+repr((x[:300],want[:280],got[:280])))
        if len(want)>2*1024*1024:raise ValueError('output size')
        if sample is None:sample=[x,want]
        seen.add(x);outs.add(want);changed+=x!=want;tot+=1;local+=1
        if local>30:raise ValueError('too many cases')
    if local<7:raise ValueError('less than seven documents per seed')
if len(seen)<8 or len(outs)<4 or changed<7:raise ValueError('trivial data')
print(json.dumps(dict(example=sample,unique_inputs=len(seen),unique_outputs=len(outs),small_agreement=tot,changed=changed)))
