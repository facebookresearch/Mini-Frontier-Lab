"""One-shot blind target implementation, separately labeled from actual terminal-agent attempts."""
from live import *
from single import only_code
from samplefacts import base
from cleanfiles import python as pycode
import random,concurrent.futures as F,re
O=R/'blind';O.mkdir(exist_ok=True)
TARGET={'make':('/work/policy.mk','one self-contained GNU Make 4.3 include with only Make evaluation'),'sed':('/work/filter.sed','a complete GNU sed 4.9 script (-E -n, --sandbox) with no external helpers'), 'flowxml':('/work/migrate.xsl','one complete XSLT 1.0 stylesheet for libxslt with EXSLT node-set'),'xslt':('/work/migrate.xsl','one complete XSLT 1.0 stylesheet for libxslt with EXSLT node-set'),'irsql':('/work/report.sql','one complete SQLite installation script'),'sql':('/work/report.sql','one complete SQLite installation script'),'trigger':('/work/install.sql','one complete SQLite installation script'),'irjq':('/work/filter.jq','one complete jq 1.6 filter'),'jq':('/work/filter.jq','one complete jq 1.6 filter'),'printps':('/work/layout.ps','a complete stand-alone PostScript Level 3 procset defining layoutJob')}
def once(p):
    s=p.name;m=method(s);dg=digest(p);d=O/s;d.mkdir(exist_ok=True);out=d/(dg+'.json')
    if out.exists():return
    try:
        path,what=TARGET.get(m,('/usr/local/bin/'+s,'an executable Python 3.12 script with standard library and the public dependencies in the issue. Use an appropriate algorithm. If importing supplied source add /work to sys.path'))
        pub=(p/'instruction.md').read_text()+'\nShip files:\n'
        for f in sorted((p/'environment/work').glob('*')):
            if f.is_file():pub+='\n---'+f.name+'---\n'+f.read_text()[:(18000 if f.name=='model.py' else 4500)]
        prompt='You are implementing a real engineering ticket in one careful attempt. Return ONLY '+what+'. No explanation or markdown. File destination: '+path+'. Work from the public ticket, shipped prototype and example. Do not assume access to tests or other resources. Implement the COMPLETE specified behavior including multi-stage state and edge semantics.'
        ans=d/(dg+'.src')
        if not ans.exists():
            c=only_code(prompt,pub,'d',True,11000,.35);blocks=re.findall(r'(?ms)^\s*```[^\n]*\n(.*?)^\s*```\s*$',c)
            if blocks:c=max(blocks,key=len)
            if m not in TARGET:
                c=pycode(c)
                if not c.startswith('#!'):c='#!/usr/bin/env python3\n'+c
            ans.write_text(c.strip()+'\n');ans.chmod(0o755)
        z=subprocess.run(['docker','run','--rm','--network=none','--cpus=2','--memory=4g','--pids-limit=100','--tmpfs','/tmp:rw,size=140m','-e','ANSWER='+path,'-e','PYTHONDONTWRITEBYTECODE=1','-v',str(ans)+':/candidate:ro','-v',str(p)+':/project:ro',base(m),'sh','-c','mkdir -p /work && cp -a /project/environment/work/. /work/ && cp -a /project/tests /tests && cp /candidate "$ANSWER" && chmod 755 "$ANSWER" && sh /tests/test.sh; cat /logs/verifier/reward.txt'],capture_output=True,timeout=280)
        reward=z.stdout.strip().splitlines()[-1:] or [b''];ok=reward==[b'1'];measured=reward[0] in (b'0',b'1');js(out,dict(ok=ok,measured=measured,dg=dg,method=m,reason=z.stderr.decode(errors='replace')[-500:]))
        print('BLIND',s,measured,ok,flush=True)
    except Exception as e:(d/'error').write_text(repr(e)[:900])
if __name__=='__main__':
    ex=F.ThreadPoolExecutor(int(sys.argv[1]));seen=set();g=random.Random(879)
    while True:
        arr=list((R/'finalpool').iterdir());g.shuffle(arr);arr.sort(key=lambda p:method(p.name) not in ('flowxml','xslt','levels','pareto','sed','printps','irsql','trigger'))
        jobs=0
        for p in arr:
            if jobs>=max(0,2*int(sys.argv[1])-ex._work_queue.qsize()):break
            if p.name in seen:continue
            if (R/'sealpool'/p.name).is_dir():p=R/'sealpool'/p.name
            seen.add(p.name);ex.submit(once,p);jobs+=1
        time.sleep(5)
