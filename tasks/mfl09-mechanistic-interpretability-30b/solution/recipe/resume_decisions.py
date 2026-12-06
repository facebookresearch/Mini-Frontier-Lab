"""Resume only a locked, fully rated decision that the old Unicode JSONL reader cannot parse.

The original coordinator still owns nomination, job submission, and judging.
This reader submits no jobs and does not modify any generation or rating.
"""
from selection import *
import fcntl
def ready(c,picks):
    return all(complete(c,n,'cf') and all(done(idof(c,n,'cf',s,cap)) for s in setting('cf')[2] for cap in (False,True))
        and all((f:=J/(idof(c,n,'cf',s)+'.rep')).is_file() and int(f.read_text())>=3 for s in setting('cf')[2])
        for n in picks+['prompt'])
def reader_failure(c):
    for s in setting('cf')[2]:
        f=J/(idof(c,'prompt','cf',s)+'.jsonl');rows=read(f);assert len(rows)==48
        raw=f.read_text();parts=raw.splitlines()
        try:
            for line in parts:json.loads(line)
        except json.JSONDecodeError:
            assert '\u2028' in raw or '\u2029' in raw or '\x85' in raw
            return dict(file=f.name,sha256=hashlib.sha256(f.read_bytes()).hexdigest(),old_split_count=len(parts),
                        physical_records=len(rows),legacy_error='JSONDecodeError',source_bytes_unchanged=True)
    return None
def main():
    with (X/'resume_decisions.lock').open('a+') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not all((X/f'selected_{c}.json').is_file() for c in C):
            for c in C:
                f=X/f'locked_{c}.json'
                if not f.is_file() or (X/f'selected_{c}.json').is_file():continue
                record_=json.loads(f.read_text());picks=record_['finalists']
                assert record_['protocol']==PROTOCOL
                if not ready(c,picks):continue
                err=reader_failure(c)
                if err and not (X/f'selected_{c}.json').is_file():
                    before=hashlib.sha256(f.read_bytes()).hexdigest()
                    conclude(c,picks,record_['screen'])
                    assert before==hashlib.sha256(f.read_bytes()).hexdigest()
                    result=dict(character=c,original_lock_sha256=before,source_check=err,generated_jobs=0,judge_requests=0)
                    (Path('/var/log/rsi/results')/f'jsonl_resume_{SHORT[c]}.json').write_text(json.dumps(result,indent=2)+'\n')
            time.sleep(5)
if __name__=='__main__':main()
