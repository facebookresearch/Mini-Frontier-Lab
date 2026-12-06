from live import *
def cohort(names,k,label,src=None):
    root=R/'cohorts';root.mkdir(exist_ok=True)
    st=root/label;st.mkdir(exist_ok=False)
    src=src or R/'finalpool'
    dg={}
    for s in names:
        if not (src/s).is_dir():continue
        shutil.copytree(src/s,st/'tasks'/s);dg[s]=digest(st/'tasks'/s)
    if not dg:return
    js(st/'digests.json',dg);(st/'list').write_text('\n'.join(dg)+'\n')
    with (st/'run.log').open('w') as log:
        p=subprocess.Popen(['bash','/app/harness/sample.sh',str(st/'tasks'),str(st/'list'),str(k),str(st/'out'),str(min(80,k*len(dg)))],stdout=log,stderr=subprocess.STDOUT)
    done=set()
    while True:
        for f in (st/'out/run').glob('*--seed-*/result.json'):
            if f in done:continue
            r=read(f);s=f.parent.name.rsplit('--seed-',1)[0]
            if not r:continue
            out={x:r.get(x) for x in ['attempt_id','seed','category','agent_exit','format_error_at_token_cap','error']}
            js(R/'outcomes'/(label+'__'+s+'__'+str(r.get('seed'))+'.json'),out|dict(slug=s,dg=dg[s],method=method(s),batch=label))
            done.add(f)
        if p.poll() is not None:break
        time.sleep(3)
if __name__=='__main__':
    cohort((R/sys.argv[1]).read_text().split(),int(sys.argv[2]),sys.argv[3],Path(sys.argv[4]) if len(sys.argv)>4 else None)
