"""Check the deployed query against independently evaluated document reports."""
from pathlib import Path
import json,sqlite3,sys,time,os
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'spec'))
import semantics,profiles
SCHEMA=(ROOT/'spec/schema.sql').read_text()
SEEDS=__SEEDS__
MAX_LEVEL=__LEVEL__
def canon(x):return json.dumps(x,allow_nan=False,separators=(',',':'),sort_keys=True,ensure_ascii=True)
def main(capture=False,extra=False):
    query=Path('/work/report.sql').read_text()
    seeds=([941563240159413,1966101486365,5941267921512,55181396942,719234065145317,812651,14179717113] if extra else SEEDS)
    distinct=set();max_cpu=0.;first=True
    for i in range(0,len(seeds)+1,3):
        db=sqlite3.connect(':memory:');db.executescript(SCHEMA);want={};docset=[]
        for t,seed in enumerate(seeds[i:i+3]):
            level=1+(i+t)%MAX_LEVEL
            job=json.loads(canon(profiles.make(seed,level)))
            exp=semantics.compute(json.loads(canon(job)));key=[11,-4,207][t]+i
            db.execute('INSERT INTO source_documents VALUES(?,?)',(key,canon(job)))
            want[key]=canon(exp);distinct.add(canon(exp));docset.append({'batch_id':key,'payload':job})
        db.commit();db.execute('PRAGMA query_only=ON')
        start=time.process_time();db.set_progress_handler(lambda:int(time.process_time()-start > (4.0 if capture else 60.0)),4000)
        got={}
        for row in db.execute(query):
            if len(row)!=2 or type(row[0])!=int or row[0] in got or not isinstance(row[1],(str,bytes)):
                raise ValueError('expected two columns, one integer ID and JSON text per input row')
            got[row[0]]=canon(json.loads(row[1]))
        dt=time.process_time()-start;max_cpu=max(dt,max_cpu)
        if got!=want:raise ValueError(f'report mismatch, example got {str(got)[:340]} vs {str(want)[:340]}')
        if capture and first:
            (Path('/capture')/'example.json').write_text(json.dumps(docset,indent=1)+'\n')
            (Path('/capture')/'example-result.json').write_text(json.dumps([[k,json.loads(v)] for k,v in want.items()],indent=1)+'\n')
        first=False;db.close()
    if capture:(Path('/capture')/'diversity.json').write_text(json.dumps(dict(distinct=len(distinct),max_cpu=max_cpu)))
    print('All document batches matched their specified reports')
if __name__=='__main__':main()
