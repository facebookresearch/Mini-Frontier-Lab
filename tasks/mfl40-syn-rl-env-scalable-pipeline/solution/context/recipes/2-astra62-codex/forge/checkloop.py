from pathlib import Path
import json,subprocess,time,shutil,hashlib,os,traceback
from api import ROOT
from sharedhash import digest
OUT=Path('/app/output/tasks')
def versioned_copy(src,dst):
    tmp=dst.parent/('.'+dst.name+'-copy')
    if tmp.exists():shutil.rmtree(tmp)
    shutil.copytree(src,tmp)
    if dst.exists():
        archive=ROOT/'old-deliveries';archive.mkdir(exist_ok=True)
        os.rename(dst,archive/(dst.name+'-'+str(time.time_ns())))
    os.rename(tmp,dst)
def run(batch, names):
    d=ROOT/'admissions'/batch
    tasks=d/'tasks';tasks.mkdir(parents=True)
    for t,key in names:shutil.copytree(t,tasks/t.name)
    with (d/'check.log').open('w') as out:
        res=subprocess.run(['bash','/app/harness/check_tasks.sh',str(tasks),'','12'],stdout=out,stderr=subprocess.STDOUT)
    result=d/'check_results/results.json'
    if not result.exists():raise ValueError((res.returncode,(d/'check.log').read_text()[-850:]))
    rows={r['task']:r for r in json.loads(result.read_text())}
    for t,key in names:
        r=rows[t.name]
        ok=bool(r.get('admitted') and not r.get('probe_pass') and r.get('probes',{}).get('touch')==0)
        rec=dict(slug=t.name,hash=key,success=ok,batch=batch)
        (ROOT/'checkbooks'/(t.name+'.json')).write_text(json.dumps(rec))
        if ok:
            versioned_copy(tasks/t.name,ROOT/'admitted'/t.name)
            if (OUT/t.name).exists() or len(list(OUT.iterdir()))<400:
                versioned_copy(tasks/t.name,OUT/t.name)
        else:
            logs=[]
            for f in sorted((d/'check_results'/t.name).rglob('test-output.txt')):
                if 'oracle' in str(f):logs.append(str(f.relative_to(d))+'\n'+f.read_text(errors='replace')[-1000:])
            (ROOT/'checkbooks'/(t.name+'.failure')).write_text(json.dumps(r,indent=1)+'\n'+'\n'.join(logs))
        print(time.strftime('%H:%M:%S'),batch,t.name,'admitted' if ok else 'FAILED',flush=True)
if __name__=='__main__':
    while True:
        todo=[]
        for t in sorted((ROOT/'reviewed').iterdir(),key=lambda t:t.stat().st_mtime_ns):
            if t.name.startswith('.') or not(t/'task.toml').is_file():continue
            key=digest(t)
            rec=ROOT/'checkbooks'/(t.name+'.json')
            if rec.exists() and json.loads(rec.read_text()).get('hash')==key:continue
            todo.append((t,key))
        if not todo:time.sleep(4);continue
        # Allow the batch to fill for parallel checks while fresh tasks are arriving.
        if len(todo)<6 and time.time()-todo[0][0].stat().st_mtime<16:
            time.sleep(3);continue
        try:run('set-'+str(time.time_ns()),todo[:30])
        except Exception:print(traceback.format_exc()[-1600:],flush=True);time.sleep(5)
