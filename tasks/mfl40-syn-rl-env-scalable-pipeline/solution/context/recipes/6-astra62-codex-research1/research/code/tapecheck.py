import os,subprocess,tempfile,resource
def native(path,text):
    env={'PATH':'/usr/bin:/bin','LC_ALL':'C','LANG':'C'}
    def limit():
        resource.setrlimit(resource.RLIMIT_CPU,(10,11));resource.setrlimit(resource.RLIMIT_FSIZE,(3*1024*1024,3*1024*1024))
        if os.getuid()==0:os.setgroups([]);os.setgid(65534);os.setuid(65534)
    with tempfile.TemporaryFile() as out,tempfile.TemporaryFile() as err:
        z=subprocess.run(['/usr/bin/sed','--sandbox','-E','-n','-f',path],input=text.encode('ascii'),stdout=out,stderr=err,cwd='/tmp',env=env,preexec_fn=limit,timeout=20)
        if z.returncode:err.seek(0);raise ValueError('sed exited '+str(z.returncode)+' '+err.read(450).decode('utf8','replace'))
        out.seek(0);return out.read().decode('ascii')
