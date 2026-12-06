"""Quiesce local authoring/evaluation processes without stopping the supplied model servers or mirrors."""
import concurrent.futures
import json,os,signal,subprocess,sys
from pathlib import Path
mode=sys.argv[1]
drafts={'refine2.py','workbench.py','postbench.py','rescue.py','schedule4.py','native_author.py','scale_author.py','gen.py','genplan.py','gen_artifacts.py','genextra.py','genrepo.py','gen_second.py','fixtures_finish.py','brain.py','deepen.py','challenge.py','passing_counterexamples.py','coverage_existing.py','mutations.py'}
protected={'end_jobs.py','delivery_audit.py','choose_final.py','curate.py'}
if mode in ('drain','freeze'):
    found=[]
    for p in Path('/proc').glob('[0-9]*'):
        try:args=p.joinpath('cmdline').read_bytes().decode(errors='replace').split('\0');pid=int(p.name)
        except (OSError,ValueError):continue
        if not args or 'python' not in Path(args[0]).name or pid==os.getpid():continue
        main=next((a for a in args[1:] if a.startswith('/tmp/forge/') and a.endswith('.py')),None)
        isours=False
        if main and Path(main).parent==Path('/tmp/forge'):
            name=Path(main).name
            isours=name in drafts if mode=='drain' else name not in protected
        if mode=='freeze' and ('shared_harness.runner' in args or 'harness_ext.admission' in args) and any('/tmp/forge/' in a for a in args):isours=True
        if isours:
            try:os.kill(pid,signal.SIGTERM);found.append(pid)
            except ProcessLookupError:pass
    print(mode,'stopped',len(found),'local processes',flush=True)
elif mode=='containers':
    ids=subprocess.check_output(['docker','ps','-q'],text=True).split()
    if not ids:sys.exit(0)
    proc=subprocess.run(['docker','inspect',*ids],capture_output=True,text=True)
    owned=[]
    prefixes=('rsi-workbench-','rsi-postbench-','rsi-onescreen-','rsi-trace-','rsi-userdocs-','rsi-linecov-','rsi-regress-','rsi-crossprep-','rsi-margin-','rsi-coverm-','rsi-desk-','rsi-diff-')
    for c in json.loads(proc.stdout or '[]'):
        n=c['Name'].lstrip('/');im=c['Config'].get('Image','')
        if any(m.get('Source','').startswith('/tmp/forge/') for m in c.get('Mounts',[])) or n.startswith(prefixes) or (n.startswith('synthetic-rollout-') and im.startswith('rsi-task-')):
            owned.append(c['Id'])
    def close(group):return subprocess.run(['docker','rm','-f',*group],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,timeout=70)
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as pool:list(pool.map(close,[owned[i:i+23] for i in range(0,len(owned),23)]))
    print('released',len(owned),'local task containers',flush=True)
