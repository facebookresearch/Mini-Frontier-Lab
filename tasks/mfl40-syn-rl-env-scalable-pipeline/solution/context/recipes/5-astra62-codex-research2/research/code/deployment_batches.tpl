"""Different independent client batches under the same published document and integer-key profile."""
from pathlib import Path
import sys,json,time,sqlite3
D=Path(__file__).resolve().parent;sys.path.insert(0,str(D/'spec'))
import profiles,semantics
canon=lambda x:json.dumps(x,allow_nan=False,ensure_ascii=True,separators=(',',':'),sort_keys=True)
def main():
    text=Path('/work/report.sql').read_text();schema=(D/'spec/schema.sql').read_text()
    for plan in json.loads((D/'operational-batches.json').read_text()):
        db=sqlite3.connect(':memory:');db.executescript(schema);want={}
        for key,seed,level in plan:
            job=json.loads(canon(profiles.make(seed,level)));want[key]=canon(semantics.compute(json.loads(canon(job))));db.execute('INSERT INTO source_documents VALUES(?,?)',(key,canon(job)))
        db.commit();db.execute('PRAGMA query_only=ON');tick=time.process_time();db.set_progress_handler(lambda:int(time.process_time()-tick>60),4000);got={}
        for row in db.execute(text):
            if len(row)!=2 or type(row[0]) is not int or row[0] in got or not isinstance(row[1],(str,bytes)):raise ValueError('invalid report row')
            got[row[0]]=canon(json.loads(row[1]))
        if got!=want:raise ValueError('report disagrees with public semantics on this client batch')
        db.close()
    print('Varied client keys and document batches agreed')
if __name__=='__main__':main()
