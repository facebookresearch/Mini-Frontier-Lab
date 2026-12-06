"""Try auditor-proposed new small counterexamples in the actual deployment runtime."""
import os,json,copy,time,traceback,sys
sys.path.insert(0,'/src')
from pathlib import Path
from checklib import *
import model, probes
try:import guard
except:guard=None
m=os.environ['METHOD']
if m in ('synth','perf','inverse'):import answer
if m in ('jq','xslt','synth','trigger'):import checker
if m=='sql':
    schema=Path('/src/schema.sql').read_text();impl=Path('/src/program').read_text()
if m in ('xslt','jq','trigger'):impl=checker.load_impl('/src/program')
if m=='trigger':schema=Path('/src/schema.sql').read_text()
results=[];i=0
def norm(x):return json.loads(dump(x))
for d in probes.probes():
    if i>=16:break
    i+=1;rec={'idx':i};stage='construct'
    try:
        if m=='inverse':
            c,src=norm(d)
            if not model.valid(c,src):raise ValueError('proposed original source invalid')
            obs=norm(model.encode(c,src));public={'context':c,'observation':obs}
        elif m=='sql':public=normdb(schema,d)
        else:public=norm(d)
        rec['preview']=dump(public)[:450]
        if guard:
            try:rec['guard']=guard.reject(copy.deepcopy(public))
            except Exception as e:rec['guard']='guard error: '+str(e)[:150]
        stage='check'
        if m=='inverse':
            ans=norm(answer.solve(copy.deepcopy(c),copy.deepcopy(obs))); ok=roundtrip(model,c,obs,ans)
            if not ok:raise ValueError('invalid reconstruction or forward mismatch; answer='+str(ans)[:250])
        elif m=='perf':
            want=norm(model.evaluate(copy.deepcopy(public)));got=norm(answer.solve(copy.deepcopy(public)))
            if dump(got)!=dump(want):raise ValueError('want='+str(want)[:170]+' got='+str(got)[:170])
        elif m=='synth':checker.certify(public,norm(answer.solve(copy.deepcopy(public))),model)
        elif m=='sql':
            want=bag(model.report(copy.deepcopy(public)));got=sqlout(schema,impl,d,model.COLUMNS)
            if dump(got)!=dump(want):raise ValueError('want='+str(want)[:170]+' got='+str(got)[:170])
        elif m in ('jq','xslt'):
            got,want,_=checker.comparison(impl,public,model)
            if got!=want:raise ValueError('want='+str(want)[:170]+' got='+str(got)[:170])
        elif m=='trigger':
            for j,(got,want) in enumerate(checker.snapshots(impl,d,model,schema)):
                if dump(got)!=dump(want):raise ValueError('prefix='+str(j)+' want='+str(want)[:140]+' got='+str(got)[:140])
        rec['ok']=True;rec.pop('preview',None)
    except Exception as e:rec.update(ok=False,stage=stage,error=repr(e)[:540])
    results.append(rec)
print(json.dumps(results,ensure_ascii=True))
