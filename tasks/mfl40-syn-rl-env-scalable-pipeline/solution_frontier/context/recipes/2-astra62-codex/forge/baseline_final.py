import concurrent.futures as cf
import json, subprocess, time
from pathlib import Path
from desk import image_tag
from selection import read
from api import ROOT

checks = ROOT/'final-baseline-check'
checks.mkdir(exist_ok=True)
rows = read(ROOT/'selection/published.json')
def check(r):
    n,k = r['name'],r['key']
    t = Path(r['path'])
    if 'COMMAND_TIMEOUT = 25\n' not in (t/'tests/verify.py').read_text():return
    cmd = ['docker','run','--rm','--network=none','--memory=2048m','--cpus=2','--pids-limit=128','--name','rsi-baselinefinal-'+n,'-v',str(t/'tests')+':/frozen:ro','--entrypoint','/bin/sh',image_tag(t/'environment'),'-c','cp -a /frozen /tests && install -m 755 /work/baseline.py /usr/local/bin/'+n+' && sh /tests/test.sh && cat /logs/verifier/reward.txt']
    p = subprocess.run(cmd,capture_output=True,text=True)
    (checks/(n+'.log')).write_text(p.stdout+p.stderr)
    result=p.stdout.strip().splitlines()[-1:] if p.returncode==0 else []
    if result==['1']:
        finding=ROOT/'specific-findings'/n/(k+'.txt')
        finding.parent.mkdir(exist_ok=True)
        finding.write_text('The public baseline installed unchanged earns reward 1 under the documented resource limits. Reproduced on the final candidate in '+str(checks/(n+'.log')))
    print(n, result, flush=True)
with cf.ThreadPoolExecutor(max_workers=28) as ex:
    list(ex.map(check,[r for r in rows if r['kind']=='perf_prompt']))
