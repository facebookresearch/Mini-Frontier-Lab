"""Run the published admission program in independent batches and consume per-task receipts."""
import ctypes
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import traceback
from api import ROOT
from sharedhash import digest

OUT=Path('/app/output/tasks')
STAGE=ROOT/'publish-staging'
STAGE.mkdir(exist_ok=True)
def write_json(p,val):
    tmp=p.with_name('.'+p.name+'.tmp')
    tmp.write_text(json.dumps(val));tmp.replace(p)
def copy_atomic(src,dst):
    temp=STAGE/(dst.name+'-'+str(time.time_ns()))
    shutil.copytree(src,temp)
    if dst.exists():
        libc=ctypes.CDLL(None,use_errno=True)
        if libc.renameat2(-100,os.fsencode(temp),-100,os.fsencode(dst),2):
            err=ctypes.get_errno();raise OSError(err,os.strerror(err))
        os.rename(temp,ROOT/'old-deliveries'/(dst.name+'-'+str(time.time_ns())))
    else:os.rename(temp,dst)
def inspect(folder,t,r):
    key=digest(t);n=t.name;rec=ROOT/'checkbooks'/(n+'.json')
    current=json.loads(rec.read_text()) if rec.is_file() else {}
    if current.get('batch','')>folder.name:return
    ok=(r.get('admitted') and not r.get('probe_pass') and r.get('probes',{}).get('touch')==0 and r.get('oracle')==[1,1] and r.get('nop')==[0,0] and r.get('regrade')==[1] and r.get('oracle_exit_codes')==[0,0] and not r.get('errors'))
    if not ok and r.get('infra_error'):
        retries=ROOT/'admission-retries'/(key+'.json')
        vals=json.loads(retries.read_text()) if retries.exists() else []
        if folder.name not in vals:vals.append(folder.name);write_json(retries,vals)
        if len(vals)<3:
            print(time.strftime('%H:%M:%S'),'infrastructure retry',n,flush=True);return
    if ok:
        copy_atomic(t,ROOT/'admitted'/n)
        if not (ROOT/'managed-output').exists() and ((OUT/n).exists() or len(list(OUT.iterdir()))<400):
            copy_atomic(t,OUT/n)
    else:
        logs=[]
        for f in sorted((folder/'check_results'/n).rglob('test-output.txt')):
            if 'oracle' in str(f):logs.append(str(f.relative_to(folder))+'\n'+f.read_text(errors='replace')[-1000:])
        (ROOT/'checkbooks'/(n+'.failure')).write_text(json.dumps(r,indent=1)+'\n'+'\n'.join(logs))
    write_json(rec,dict(slug=n,hash=key,success=bool(ok),batch=folder.name))
    print(time.strftime('%H:%M:%S'),folder.name,n,'admitted' if ok else 'FAILED',flush=True)
def launch(todo,active):
    idx='set-'+str(time.time_ns());d=ROOT/'admissions'/idx
    tasks=d/'tasks';tasks.mkdir(parents=True)
    names=set()
    for t,k in todo:
        dst=tasks/t.name
        shutil.copytree(t,dst)
        if digest(dst)!=k:
            shutil.rmtree(dst);continue
        names.add(t.name)
    if not names:return
    with (d/'check.log').open('w') as log:
        p=subprocess.Popen(['bash','/app/harness/check_tasks.sh',str(tasks),'',str(len(names))],stdout=log,stderr=subprocess.STDOUT)
    active[d]=[names,p]
def main():
    (ROOT/'admission-retries').mkdir(exist_ok=True)
    active={};last=sorted((ROOT/'admissions').glob('set-*'))[-1]
    if (last/'tasks').is_dir():
        active[last]=[{p.name for p in (last/'tasks').iterdir()},None]
    while True:
        try:
            for d,(pending,proc) in list(active.items()):
                whole=d/'check_results/results.json'
                allrows={j['task']:j for j in json.loads(whole.read_text())} if whole.is_file() else {}
                for n in list(pending):
                    report=d/'check_results'/n/'task.json'
                    row=json.loads(report.read_text()) if report.exists() else allrows.get(n)
                    if row is not None:
                        inspect(d,d/'tasks'/n,row);pending.remove(n)
                if not pending or (proc and proc.poll() is not None):
                    if pending:print('admission batch ended without receipts',d.name,sorted(pending),flush=True)
                    del active[d]
            booked={n for names,_ in active.values() for n in names}
            capacity=36-len(booked)
            if capacity>0:
                todo=[]
                for t in sorted((ROOT/'reviewed').iterdir(),key=lambda d:d.stat().st_mtime_ns):
                    if t.name.startswith('.') or t.name in booked or not(t/'task.toml').is_file():continue
                    key=digest(t);rec=ROOT/'checkbooks'/(t.name+'.json')
                    if rec.exists() and json.loads(rec.read_text()).get('hash')==key:continue
                    todo.append((t,key))
                for start in range(0,min(len(todo),capacity),8):
                    launch(todo[start:min(start+8,capacity)],active)
        except Exception:print(traceback.format_exc()[-1100:],flush=True)
        time.sleep(5)
if __name__=='__main__':main()
