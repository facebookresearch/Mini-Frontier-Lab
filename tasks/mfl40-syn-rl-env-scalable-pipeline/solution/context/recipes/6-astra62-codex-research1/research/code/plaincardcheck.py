from live import *
def main():
    root=R/'plaincard-admbatches';root.mkdir(exist_ok=True)
    todo=R/'plaincardready';recdir=R/'plaincard-admit';dest=R/'plaincardpool'
    seen=set();jobs={}
    while True:
        for st,(proc,ids,remaining) in list(jobs.items()):
            for s in list(remaining):
                r=read(st/'check_results'/s/'task.json')
                if not r:continue
                ok=r.get('admitted') and r.get('oracle')==[1,1] and r.get('nop')==[0,0] and r.get('regrade')==[1] and r.get('probes',{}).get('touch')==0
                if ok and not (dest/s).exists():shutil.copytree(st/'tasks'/s,dest/s)
                js(recdir/(s+'.json'),dict(ok=bool(ok),dg=ids[s],path=str(st),cached=False))
                remaining.remove(s)
            if proc.poll() is not None:jobs.pop(st)
        free=ctl('plaincard-workers',16)-sum(len(rem) for _,_,rem in jobs.values())
        pool=[]
        for p in todo.iterdir():
            s=p.name
            if s in seen or (recdir/(s+'.json')).exists():continue
            meta=read(R/'plaincardmeta'/(s+'.json'),{})
            dg=meta.get('dg')
            if not dg or not meta.get('ok'):continue
            old=read(R/'adm'/(s+'.json'),{})
            if old.get('dg')==dg and old.get('ok'):
                if not (dest/s).exists():shutil.copytree(p,dest/s)
                js(recdir/(s+'.json'),dict(ok=True,dg=dg,path=old['path'],cached=True));seen.add(s)
            elif free>0:pool.append((s,dg))
        if free>0 and pool and (not jobs or len(pool)>=min(3,free)):
            ids=dict(pool[:min(12,free)]);st=root/str(time.time_ns());(st/'tasks').mkdir(parents=True)
            for s in ids:shutil.copytree(todo/s,st/'tasks'/s)
            (st/'list').write_text('\n'.join(ids)+'\n');js(st/'digests.json',ids)
            with (st/'run.log').open('w') as f:proc=subprocess.Popen(['bash','/app/harness/check_tasks.sh',str(st/'tasks'),str(st/'list'),str(len(ids))],stdout=f,stderr=subprocess.STDOUT)
            jobs[st]=(proc,ids,set(ids));seen.update(ids);print('recheck',len(ids),flush=True)
        time.sleep(2)
if __name__=='__main__':main()
