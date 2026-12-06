"""Black-box verification against the shipped specification, with private input seeds."""
import collections, gzip, hashlib, json, os, random, resource, signal, sqlite3, subprocess, sys, tempfile, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'spec'))
import semantics, profiles

FAMILY = '__FAMILY__'
SEEDS = __SEEDS__
STAGES = __STAGES__
SCHEMA = (ROOT/'spec/schema.sql').read_text() if FAMILY == 'sql' else None
ANSWER = Path('/work') / {'sql':'report.sql','inv':'recover.py','codec':'decode.py','fast':'compute.py'}[FAMILY]
BUDGET = 12 if FAMILY == 'fast' else 60
def canon(x):
    return json.dumps(x, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False)
def json_form(v):
    return json.loads(canon(v))
def digest(v):
    return hashlib.sha256(canon(v).encode()).hexdigest()
def within_budget():
    resource.setrlimit(resource.RLIMIT_CPU, (BUDGET, BUDGET + 1))
def run_file(payload):
    with tempfile.TemporaryDirectory() as d:
        os.chmod(d, 0o755)
        inp = Path(d) / ('capture.bin' if FAMILY=='codec' else 'input.json')
        inp.write_bytes(payload); inp.chmod(0o644)
        cp = subprocess.run([sys.executable, str(ANSWER), str(inp)], cwd=d, user=65534, group=65534, extra_groups=(),
                            preexec_fn=within_budget, timeout=150, capture_output=True,
                            env={'PATH':'/usr/local/bin:/usr/bin:/bin','LC_ALL':'C.UTF-8','PYTHONDONTWRITEBYTECODE':'1','HOME':'/tmp','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'})
        if cp.returncode:
            raise RuntimeError(f'{ANSWER.name} exited {cp.returncode}: {cp.stderr[-500:].decode(errors="replace")}')
        result = json.loads(cp.stdout)
        canon(result)  # require a finite JSON value
        return result
def db_input(job):
    db = sqlite3.connect(':memory:')
    db.execute("PRAGMA foreign_keys=ON")
    db.executescript(SCHEMA)
    db.execute("PRAGMA defer_foreign_keys=ON")
    for table, rows in job.items():
        if rows:
            quoted='"'+table.replace('"','""')+'"'
            db.executemany('INSERT INTO '+quoted+' VALUES ('+','.join('?' for _ in rows[0])+')', rows)
    db.commit()
    db.execute('PRAGMA query_only=ON')
    return db
def bag(values):
    return collections.Counter(tuple(r) for r in values)
def one(seed, scale, *, capture, gold):
    global example, baseline_max
    job = json_form(profiles.make(seed, scale))
    if FAMILY=='sql':
        db = db_input(job)
        expected = list(semantics.report(db))
        t = time.process_time()
        db.set_progress_handler(lambda: int(time.process_time() - t > BUDGET), 10000)
        actual = list(db.execute(ANSWER.read_text()))
        if bag(actual) != bag(expected):
            raise ValueError(f'report mismatch: actual {str(actual)[:700]}, expected {str(expected)[:700]}')
        db.close()
        signature = digest(sorted(map(canon,expected)))
        if capture and example is None: example=(job,expected)
    elif FAMILY=='inv':
        actual = run_file(canon(job).encode())
        if not semantics.accept(job, actual):
            raise ValueError('reconstruction does not satisfy semantics.accept for this job')
        signature=digest(job)
        if capture and example is None: example=(job,actual)
    elif FAMILY=='codec':
        if not semantics.valid(job): raise ValueError('profile violates logical data model')
        payload = bytes(semantics.encode(job))
        actual = run_file(payload)
        if not semantics.valid(actual) or bytes(semantics.encode(actual)) != payload:
            raise ValueError('decoded object is not valid or does not reproduce the supplied bytes')
        signature=hashlib.sha256(payload).hexdigest()
        if capture and example is None: example=(payload,actual)
    else:
        payload=canon(job).encode()
        actual=run_file(payload)
        if scale <= 2:
            t=time.process_time()
            expected=semantics.evaluate(job)
            baseline_max=max(baseline_max,time.process_time()-t)
            if canon(actual) != canon(expected):
                raise ValueError(f'disagreement with direct semantics: got {str(actual)[:500]}, expected {str(expected)[:500]}')
        elif not capture and digest(actual)!=gold[str(seed)+':'+str(scale)]:
            raise ValueError('incorrect result for full-size job')
        elif capture: gold[str(seed)+':'+str(scale)]=digest(actual)
        signature=digest(actual)
        if capture and example is None: example=(job,actual)
    return signature
def main(capture=False):
    global baseline_max,example
    example=None;baseline_max=0
    gold={} if capture or FAMILY!='fast' else json.loads((ROOT/'expected-digests.json').read_text())
    distinct=set()
    for i,(seed,scale) in enumerate(zip(SEEDS,STAGES)):
        try:
            distinct.add(one(seed,scale,capture=capture,gold=gold))
        except Exception as exc: raise RuntimeError(f'case {i+1} (seed={seed}, scale={scale}) failed') from exc
    if capture:
        folder=Path('/capture')
        x,y=example
        if FAMILY=='codec': (folder/'example.bin').write_bytes(x)
        else: (folder/'example.json').write_text(json.dumps(x,indent=1,ensure_ascii=True)+'\n')
        (folder/'example-result.json').write_text(json.dumps(y,indent=1,ensure_ascii=True)+'\n')
        (folder/'gold.json').write_text(json.dumps(gold,sort_keys=True))
        (folder/'diversity.json').write_text(json.dumps({'distinct':len(distinct),'small_slow_seconds':baseline_max}))
    print(f'{len(SEEDS)} inputs passed')
if __name__=='__main__': main()
