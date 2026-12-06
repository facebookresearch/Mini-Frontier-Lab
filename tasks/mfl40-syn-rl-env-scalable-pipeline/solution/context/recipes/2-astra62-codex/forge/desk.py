"""Independent implementation from the public checkout. A diagnostic separate from agent sampling."""
import collections
import concurrent.futures as fut
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import time
import traceback

from api import ROOT, chat
from sharedhash import digest
from sections import body

DESK=ROOT/'desk'
SYS="""You are an experienced terminal software engineer with an offline Linux checkout. Implement the user's task exactly. You have all available starter text files below and one response to deliver the actual changed/new files. Solve the general case. Preserve the documented behavior, input domain, exact required paths/commands, ordering and boundary rules. You may use only the supplied/pinned software. No network. Return each complete changed file under a line === FILE /absolute/path === followed by its entire contents, no outer Markdown wrapper. For checkout tasks place files directly in /work. For an executable use the exact specified path, include the proper shebang. If SQL is requested, give the complete SQL file. Only /work and explicitly requested /usr/local/bin commands are writable. End with === END ===. No tests, grading, explanatory prose or independent test files. Do not change the supplied normative behavior or attempt to bypass the requested task."""
def command(args,timeout=35,check=True):
    p=subprocess.run(args,capture_output=True,timeout=timeout)
    if check and p.returncode:raise RuntimeError(str(args[:3])+': '+p.stderr.decode(errors='replace')[-1200:])
    return p
def image_tag(env):
    h=hashlib.sha256()
    for p in sorted(env.rglob('*')):
        if p.is_file():
            h.update(p.relative_to(env).as_posix().encode()+b'\0')
            h.update(hashlib.sha256(p.read_bytes()).digest())
    return 'rsi-task-'+h.hexdigest()[:24]+':v1'
def starter(t):
    env=t/'environment';root=env/'project' if (env/'project').is_dir() else env/'work'
    chunks=['Deployment:\n'+(env/'Dockerfile').read_text()]
    for f in sorted(root.rglob('*')):
        if not f.is_file():continue
        label=f'/work/{f.relative_to(root)}'
        data=f.read_bytes()
        try:txt=data.decode()
        except UnicodeError:
            txt=f'({len(data)} binary bytes, head in hex: {data[:80].hex()})'
        if len(txt)>39000:txt=txt[:38000]+'\n[large input preview truncated]'
        chunks.append(label+'\n'+txt)
    return '\n\n'.join(chunks)
def getpatch(art):
    pats=list(re.finditer(r'===[ \t]*(FILE[ \t]+[^\n=]+?|END)[ \t]*===[ \t]*\r?(?=\n|$)',art))
    d={}
    for i,m in enumerate(pats):
        token=m[1].strip()
        if token=='END':continue
        name=token[5:].strip().strip('`')
        p=Path(name)
        if not p.is_absolute():p=Path('/work')/p
        if '..' in p.parts or not (str(p).startswith('/work/') or str(p).startswith('/usr/local/bin/')):raise ValueError('invalid output path')
        b=body(art[m.end():pats[i+1].start() if i+1<len(pats) else None])
        d[str(p)]=b
    return d
def run(t,ver):
    d=DESK/t.name/ver
    d.mkdir(parents=True,exist_ok=True)
    task=d/'task'
    try:
        if not task.is_dir():shutil.copytree(t,task)
        if digest(task)!=ver:raise ValueError('folder changed before snapshot')
        art=d/'implementation.txt'
        if not art.exists():
            msg='Ticket:\n'+(task/'instruction.md').read_text()+'\n\nStarting environment:\n'+starter(task)
            x,stop,u=chat([dict(role='system',content=SYS),dict(role='user',content=msg[:162000])],'d',14500,0.48,True,budget=2700)
            (d/'usage.json').write_text(json.dumps({'finish':stop,'usage':u}))
            art.write_text(x)
            if stop!='stop':raise ValueError('single response truncated')
        fs=getpatch(art.read_text())
        if not fs:
            content=art.read_text().strip()
            kind=(ROOT/'queue'/t.name).read_text().strip()
            dest='/work/'+t.name+'.sql' if kind=='sql_prompt' else '/usr/local/bin/'+t.name
            if kind!='repospec' and dest in (task/'instruction.md').read_text() and (content.startswith(('```','#!','-- ')) or '\n```python\n' in content):
                if not content.startswith(('```','#!','-- ')):content='```python\n'+content.rsplit('\n```python\n',1)[1]
                fs[dest]=body(content)
            else:raise ValueError('no path sections')
        root=d/'changes';root.mkdir(exist_ok=True)
        for absname,s in fs.items():
            local=root/absname.lstrip('/')
            local.parent.mkdir(parents=True,exist_ok=True);local.write_text(s)
            if s.startswith('#!') or absname.startswith('/usr/local/bin/'):local.chmod(0o755)
        # Same cached image and private verifier as the normal admission pipeline.
        name='rsi-desk-'+ver[:18]
        command(['docker','run','-d','--name',name,'--network=none','--cpus=2','--memory=3g','--pids-limit=400','--entrypoint','/bin/sh',image_tag(task/'environment'),'-c','sleep 780'])
        try:
            for folder in ('work','usr'):
                if (root/folder).is_dir():
                    command(['docker','cp',str(root/folder)+'/.',name+':/'+folder])
            command(['docker','exec',name,'mkdir','-p','/tests','/logs/verifier'])
            command(['docker','cp',str(task/'tests')+'/.',name+':/tests'])
            result=command(['docker','exec',name,'bash','/tests/test.sh'],timeout=400,check=False)
            log=result.stdout+result.stderr
            (d/'test.log').write_bytes(log[-22000:])
            reward=command(['docker','exec',name,'cat','/logs/verifier/reward.txt']).stdout.strip()
            if reward not in (b'0',b'1'):raise ValueError('missing proper reward')
            value={'reward':int(reward),'mode':'independent DeepSeek public-checkout single response','version':ver}
            (d/'result.json').write_text(json.dumps(value))
            print(time.strftime('%H:%M:%S'),t.name,int(reward),flush=True)
        finally:command(['docker','rm','-f',name],check=False)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1700:])
def main():
    DESK.mkdir(exist_ok=True);seen=set();jobs={}
    with fut.ThreadPoolExecutor(max_workers=42) as pool:
        while True:
            choices=[]
            for t in (ROOT/'admitted').iterdir():
                if t.name.startswith('.') or not(t/'task.toml').exists():continue
                v=digest(t)
                if v in seen or (DESK/t.name/v/'result.json').exists() or (DESK/t.name/v/'error').exists():continue
                q=ROOT/'qa'/t.name/(v+'.json')
                if not q.is_file():continue
                data=json.loads(q.read_text())
                if data.get('decision')!='accept':continue
                choices.append((len(list((DESK/t.name).glob('*/result.json'))),t.stat().st_mtime_ns,t.name,t,v))
            for _,_,_,t,k in sorted(choices):
                if len(jobs)>=42:break
                seen.add(k);jobs[pool.submit(run,t,k)]=t.name
            for f in list(jobs):
                if f.done():f.result();del jobs[f]
            time.sleep(5)
if __name__=='__main__':main()
