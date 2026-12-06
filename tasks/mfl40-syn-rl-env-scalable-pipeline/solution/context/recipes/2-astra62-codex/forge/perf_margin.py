from pathlib import Path
import concurrent.futures as F,json,os,re,shutil,subprocess,time,traceback
from api import ROOT
from selection import read,qualified
from cleanroom import official,inspect_final
from sharedhash import digest
from desk import image_tag
D=ROOT/'runtime-margin';D.mkdir(exist_ok=True)
def baseline(task,d):
    command=['docker','run','--rm','--network=none','--memory=2g','--cpus=2','--pids-limit=180','--name','rsi-margin-'+task.name,
       '-v',str(task/'tests')+':/frozen:ro','--entrypoint','/bin/sh',image_tag(task/'environment'),'-c',
       'cp -a /frozen /tests && install -m 0755 /work/baseline.py /usr/local/bin/'+task.name+' && bash /tests/test.sh && cat /logs/verifier/reward.txt']
    q=subprocess.run(command,capture_output=True,timeout=275)
    detail=q.stdout+q.stderr;(d/'baseline.log').write_bytes(detail[-8500:])
    return q.returncode==0 and q.stdout.strip().splitlines()[-1:]==[b'0'] and b'timed out after 90 seconds' in detail
def change(r):
    n=r['task'];source=Path(r['path']);d=D/n
    if not source.is_dir() or not (source/'environment/work/baseline.py').is_file():return
    d.mkdir(exist_ok=True)
    try:
        t=d/'candidate'/n;shutil.copytree(source,t)
        words=re.compile(r'(?<!\d)25(?=[\s\-–‑]*(?:seconds?\b|secs?\b|s\b))',re.I)
        public=t/'instruction.md';text=public.read_text();updated,number=words.subn('90',text)
        if not number or re.search('twenty[- ]five seconds',updated,re.I):return
        public.write_text(updated)
        verifier=t/'tests'/'verify.py';old=verifier.read_text()
        if old.count('COMMAND_TIMEOUT = 25\n')!=1:return
        verifier.write_text(old.replace('COMMAND_TIMEOUT = 25\n','COMMAND_TIMEOUT = 90\n'))
        with F.ThreadPoolExecutor(max_workers=2) as pool:
            b=pool.submit(baseline,t,d);off=pool.submit(official,t,d);dest,checks=off.result();slow=b.result()
        (d/'evidence.json').write_text(json.dumps({'baseline_exceeded_new_limit':slow,'admitted':qualified(checks)}))
        if slow and qualified(checks):
            k=digest(dest)
            q=inspect_final(dest,k)
            if q.get('decision')=='accept':
                print(time.strftime('%H:%M:%S'),n,'90s documented, baseline exceeded 90s, reference passed repeatedly',flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1050:])
seen=set()
with F.ThreadPoolExecutor(max_workers=12) as pool:
    while True:
        for p in (ROOT/'final-stability').glob('batch*/check_results/*/task.json'):
            r=read(p,{})
            if not r or r.get('admitted') or r.get('infra_error') or r['task'] in seen or (D/r['task']).exists():continue
            details='\n'.join(f.read_text(errors='replace')[-1800:] for f in p.parent.rglob('test-output.txt') if 'oracle' in str(f))
            if 'timed out after 25 seconds' not in details:continue
            seen.add(r['task']);pool.submit(change,r)
        time.sleep(5)
