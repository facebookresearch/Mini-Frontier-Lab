"""Recover an attempted, unmeasured blend using only screen data available at its original proposal time."""
from pathlib import Path
import fcntl,hashlib,json,time
from fusion import ALLOW,propose,form
from selection import X,G,J,C,SHORT,deadline,complete,load_spec,queue,finish,idof
from intact import nominate
RES=Path('/var/log/rsi/results')
def iso(t):return time.strftime('%FT%TZ',time.gmtime(t))
def run():
    c='terse_engineer'
    assert 'ImportError: cannot import name' in (RES.parent/'fusion_early.log').read_text()
    assert not (X/f'locked_{c}.json').exists() and time.time()<deadline(c)
    lock=X/f'fusion_{c}.lock';assert lock.is_file()
    t=lock.stat().st_mtime_ns
    assert t/1.e9<deadline(c)-32*60
    with lock.open('a+') as fd:
        fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (X/f'fusion_{c}.json').exists()
        available=[];inputs={}
        for n in sorted(ALLOW|{'base','prompt'}):
            fs=[(G if cap else J)/(idof(c,n,'sc',s,cap)+'.jsonl') for s in [372,639] for cap in (False,True)]
            if not all(f.is_file() and f.stat().st_mtime_ns<=t for f in fs):continue
            available.append(n)
            for f in fs:inputs[f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
        assert set(available)=={'base','prompt','edit','rank1'},available
        pars=sorted(set(available)&ALLOW);spec=propose(c,pars+['base']);assert spec
        spec.update(available_parents=pars,first_attempt_utc=iso(t/1.e9),proposed_utc=iso(time.time()))
        form(c,spec)
        rec=dict(character=c,original_attempt_utc=iso(t/1.e9),recovered_utc=spec['proposed_utc'],
                 original_complete_parents=pars,source_hashes=inputs,terms=spec['terms'],nomination_cutoff_utc=iso(deadline(c)))
        f=RES/'blend_recovery.json';f.write_text(json.dumps(rec,indent=2)+'\n')
    v=load_spec(c,'fusion');jobs=queue(c,'fusion',v['file'],v['scale'],priority='0zs2')
    finish(jobs);assert complete(c,'fusion','sc')
    if time.time()<deadline(c) and not (X/f'locked_{c}.json').is_file():
        nominate(c,'fusion');rec['registered_after_full_measurement']=True
    else:rec['registered_after_full_measurement']=False
    rec['measured_utc']=iso(time.time());f.write_text(json.dumps(rec,indent=2)+'\n')
if __name__=='__main__':run()
