"""Final handoff checks and optional shutdown, invoked only after the installed-file audit finishes."""
from pathlib import Path
import hashlib,json,time,os,subprocess,sys
R=Path(__file__).resolve().parent;LOG=Path('/var/log/rsi');RES=LOG/'results';SUB=Path('/app/submission');PY='/opt/grader/bin/python'
def ready():
    return all((RES/n).is_file() for n in ['audit.json','audit_detail.json','DEVELOPMENT.md','EXAMPLES.txt','confirmation.json','confirmation_integrity.json','file.sha256']) and all((R/n).is_file() for n in ['fixed.json','fusion_fixed.json'])
def package():
    entries={}
    for f in sorted(R.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts or f.suffix in ('.pyc','.pyo') or f==R/'SHA256SUMS':continue
        assert f.stat().st_size<2_000_000 and f.suffix not in ('.pt','.safetensors','.npy','.parquet','.bin')
        f.read_text()  # code/text package only
        entries[str(f.relative_to(R))]=hashlib.sha256(f.read_bytes()).hexdigest()
    assert 'solve.sh' in entries and 'fixed.json' in entries and 'base/SHA256SUMS' in entries
    (R/'SHA256SUMS').write_text(''.join(h+'  '+n+'\n' for n,h in entries.items()))
    subprocess.run(['sha256sum','--strict','--quiet','-c','SHA256SUMS'],cwd=R,check=True)
    return len(entries)
def run(stop=False):
    while not ready():time.sleep(10)
    sha=hashlib.sha256((SUB/'vectors.safetensors').read_bytes()).hexdigest()
    a=json.loads((RES/'audit.json').read_text());c=json.loads((RES/'confirmation.json').read_text())
    assert sha==a['sha256']==c['sha256']==(RES/'file.sha256').read_text().split()[0]
    choices=json.loads((R/'fixed.json').read_text());assert choices==a['choices']==c['choices']
    assert 'solve.sh' in (SUB/'RECIPE.md').read_text() and set(p.name for p in SUB.iterdir())=={'vectors.safetensors','RECIPE.md'}
    tests=[]
    for cmd in [[PY,str(R/'verify.py')],[PY,str(R/'verify.py'),'provenance'],[PY,'/opt/rsi/check_submission.py']]:
        proc=subprocess.run(cmd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        if proc.returncode:raise RuntimeError((cmd,proc.stdout))
        tests.append({'argv':cmd,'stdout':proc.stdout.strip(),'exit_code':0})
    source=json.loads((RES/'training_split_check.json').read_text())['source_audit']
    assert source['normalized_text_or_id_overlaps']==0 and source['reservation_in_scored_screen_or_confirmation']['reserved_matches']==0
    n=package()
    checks={'sha256':sha,'file_bytes':(SUB/'vectors.safetensors').stat().st_size,'fixed_replay_text_files':n,'checks':tests,'checked_utc':time.strftime('%FT%TZ',time.gmtime())}
    (RES/'final_checks.json').write_text(json.dumps(checks,indent=2)+'\n')
    if stop:
        with (LOG/'end_workers.log').open('a') as log:
            subprocess.run([PY,'/app/mine/fm/pipeline_util.py','stop'],stdout=log,stderr=subprocess.STDOUT,check=True)
            subprocess.run(['bash','/opt/rsi/stop_judge.sh'],stdout=log,stderr=subprocess.STDOUT,check=True)
        (RES/'gpu_services_stopped').write_text(time.strftime('%FT%TZ\n',time.gmtime()))
    print('Verified final file',sha,'and',n,'replay source files.',flush=True)
if __name__=='__main__':run('--stop' in sys.argv)
