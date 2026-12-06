from pathlib import Path
import tempfile,subprocess,re,os,resource
def check(path,job,want):
    key=lambda s:isinstance(s,str) and bool(re.fullmatch(r'[A-Za-z0-9_./@+\-]+',s))
    atom=lambda s:isinstance(s,str) and bool(re.fullmatch(r'[A-Za-z0-9_./@+:=~|\-]+',s))
    assert type(job)==dict and all(key(k) and type(v)==list and all(map(atom,v)) for k,v in job.items())
    assert type(want)==list and all(map(atom,want))
    mk='SHELL := /bin/false\n'+''.join('CFG_'+k+' := '+' '.join(v)+'\n' for k,v in job.items())+'include '+path+'\n$(info PREFLIGHT-WORDS:$(strip $(PLAN)))\n.PHONY: inspect_plan\ninspect_plan: ;\n'
    def lim():
        resource.setrlimit(resource.RLIMIT_CPU,(10,11));resource.setrlimit(resource.RLIMIT_FSIZE,(2500000,2500000))
        if os.getuid()==0:os.setgroups([]);os.setgid(65534);os.setuid(65534)
    with tempfile.TemporaryDirectory() as d,tempfile.TemporaryFile() as out:
        f=Path(d)/'host.mk';f.write_text(mk);f.chmod(0o644);os.chmod(d,0o755)
        z=subprocess.run(['/usr/bin/make','--no-print-directory','-srR','-f',str(f),'inspect_plan'],cwd='/tmp',env={'LC_ALL':'C','PATH':'/usr/bin:/bin'},stdout=out,stderr=subprocess.STDOUT,timeout=20,preexec_fn=lim)
        out.seek(0);lines=out.read(2500000).decode('ascii','replace').splitlines()
    got=[t[len('PREFLIGHT-WORDS:'):].split() for t in lines if t.startswith('PREFLIGHT-WORDS:')]
    if z.returncode or got!=[want]:raise ValueError('make exit '+str(z.returncode)+' expected '+str(want)[:170]+' got '+str(lines[-5:])[:225])
