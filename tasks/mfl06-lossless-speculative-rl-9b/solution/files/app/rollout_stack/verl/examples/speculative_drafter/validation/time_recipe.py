"""Time the unchanged fixed recipe on an idle node; keep all outputs outside the stack."""
import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import time

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('out',type=Path);cli.add_argument('mode',choices=['on','off'])
    cli.add_argument('steps',type=int,default=12,nargs='?')
    a=cli.parse_args()
    out=a.out.resolve();work=Path('/app/work')
    if work not in out.parents:raise ValueError('choose a new output directory below /app/work')
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise ValueError(f'output directory is not empty: {out}')
    hydra=out/'hydra';hydra.mkdir()
    stack=Path('/app/rollout_stack');op=stack/'verl/outputs'
    # Hydra's default is relative to the fixed recipe's working directory.
    # Atomically reserve that name; do not interrupt an existing run.
    op.symlink_to(hydra)
    env=dict(os.environ,RSI_SPECULATION=a.mode,TRAIN_TIMEOUT_SECONDS='5100')
    env.pop('PYTHONPATH',None)
    start=time.monotonic();utc=datetime.datetime.now(datetime.timezone.utc).isoformat()
    latest=0.;prev=-1;longest=0.;updates=[];limit=None;proc=None;stopped_at=None
    try:
        with (out/'launcher.log').open('wb') as log:
            proc=subprocess.Popen(['/app/recipes/run_rl.sh',str(out),str(a.steps)],
                       cwd=work,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            while True:
                elapsed=time.monotonic()-start;rc=proc.poll();f=out/'train.log'
                size=f.stat().st_size if f.exists() else 0
                if size!=prev:
                    if updates:longest=max(longest,elapsed-latest)
                    prev=size;latest=elapsed
                metrics=out/'metrics.jsonl'
                if metrics.exists():
                    n=metrics.read_bytes().count(b'\n')
                    while len(updates)<n:updates.append(round(elapsed,2));latest=elapsed
                gap=max(longest,elapsed-latest if updates else 0.)
                if limit is None:
                    if not updates and elapsed>=1500:limit='first-update'
                    elif elapsed>=5100:limit='run-time'
                    elif updates and gap>=600:limit='silence'
                data=dict(mode=a.mode,start_utc=utc,run_seconds=round(elapsed,2),
                          step_finish_seconds=updates,longest_logged_gap_after_first_s=round(gap,2),
                          returncode=rc,limit=limit)
                tmp=out/'timing.tmp';tmp.write_text(json.dumps(data,indent=2));tmp.replace(out/'timing.json')
                if rc is not None:break
                if limit and stopped_at is None:
                    os.killpg(proc.pid,signal.SIGTERM);stopped_at=elapsed
                elif stopped_at is not None and elapsed-stopped_at>20:
                    os.killpg(proc.pid,signal.SIGKILL)
                time.sleep(1)
        print(json.dumps(data),flush=True)
        return int(bool(rc or limit or len(updates)!=a.steps))
    finally:
        if proc is not None and proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
        if op.is_symlink() and op.resolve()==hydra:op.unlink()

if __name__=='__main__':raise SystemExit(main())
