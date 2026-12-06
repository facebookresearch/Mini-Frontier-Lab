import concurrent.futures as F
import json,os,re,shutil,subprocess,sys,time,traceback
from pathlib import PurePosixPath
from api import ROOT,chat
from actuals import public,texts
from desk import image_tag,command
from sharedhash import digest
fmt={'type':'json_schema','json_schema':{'name':'checkout_commands','schema':{'type':'object','properties':{'checks':{'type':'array','maxItems':3,'items':{'type':'object','properties':{'claim':{'type':'string','maxLength':440},'directory':{'type':'string'},'argvs':{'type':'array','maxItems':4,'items':{'type':'array','maxItems':18,'items':{'type':'string'}}}},'required':['claim','directory','argvs'],'additionalProperties':False}}},'required':['checks'],'additionalProperties':False}}}
verdict={'type':'json_schema','json_schema':{'name':'public_check','schema':{'type':'object','properties':{'decision':{'type':'string','enum':['broken_claim','probe_not_applicable']},'evidence':{'type':'string','maxLength':1060},'fix':{'type':'string','maxLength':650}},'required':['decision','evidence','fix'],'additionalProperties':False}}}
choices=set('python python3 pytest py.test node npm ruby bash sh make gmake cmake ninja ctest cargo rustc go gcc g++ cc c++ Rscript rake bundle sqlite3 javac java meson ./configure'.split())
def runcheck(t,key):
    out=ROOT/'public-check'/t.name/key;out.mkdir(parents=True,exist_ok=True)
    task=out/'task'
    try:
        shutil.copytree(t,task,dirs_exist_ok=True)
        if digest(task)!=key:raise ValueError('changed prior to snapshot')
        checkout=task/'environment/project'
        docs=[(task/'instruction.md').read_text()]
        for p in sorted(checkout.rglob('*')):
            if p.is_file() and p.name.lower().startswith('readme'):docs.append(p.read_text(errors='replace')[:6000])
        docs='\n\n'.join(docs)
        files='\n'.join(str(p.relative_to(checkout)) for p in checkout.rglob('*') if p.is_file())
        prompt="""Extract explicitly advertised build/test/demo commands to check on the fully repaired PUBLIC checkout. The trainee receives /work containing precisely the listed files plus whatever the repair creates. Include only commands which the actual ticket or bundled README clearly tells the reader to run and expects to succeed on the solved checkout, given the files it will have. Copy a short exact claim from the docs. Prefer named public regression tests and check that named files are provided or are supposed to be created by the candidate. If a public test command refers to a missing private path, do include it to demonstrate the broken claim. No invented commands, optional developer tooling, example inputs not provided, placeholders, external downloads or runtime package install. For examples needing an undocumented setup, omit. Provide directory /work or its stated subdirectory, and argvs as a consecutive list of shell-free argument vectors (e.g. [ [\"make\"], [\"make\",\"test\"] ]). No shell interpolation, globbing, pipes, redirections or long-running servers. Return an empty list if only an API or a general tool invocation with unspecified input is documented."""
        resp,stop,u=chat([dict(role='system',content=prompt),dict(role='user',content='Documentation:\n'+docs+'\n\nPublic files under /work:\n'+files)],'d',2300,0.2,False,json_mode=fmt)
        checks=json.loads(resp)['checks'];(out/'claims.json').write_text(json.dumps(checks))
        checks=[c for c in checks if c['argvs'] and c['claim'] and ' '.join(c['claim'].split()) in ' '.join(docs.split())]
        if not checks:(out/'verdict.json').write_text('{"decision":"no_applicable_claim"}');return
        name='rsi-userdocs-'+key[:18];issues=[];runs=[]
        command(['docker','run','-d','--name',name,'--network=none','--cpus=2','--memory=3g','--pids-limit=400','--entrypoint','/bin/sh',image_tag(task/'environment'),'-c','sleep 720'])
        try:
            command(['docker','cp',str(task/'solution')+'/.',name+':/solution'])
            command(['docker','exec',name,'bash','/solution/solve.sh'])
            command(['docker','exec',name,'rm','-rf','/solution'])
            for c in checks:
                wd=PurePosixPath(c['directory'])
                if not wd.is_absolute():wd=PurePosixPath('/work')/wd
                if (str(wd)!='/work' and not str(wd).startswith('/work/')) or '..' in wd.parts:continue
                for av in c['argvs']:
                    if not av or not all(isinstance(a,str) for a in av):continue
                    if av[0] not in choices and not av[0].startswith('./'):continue
                    result=command(['docker','exec','-w',str(wd),'-e','GOTOOLCHAIN=local','-e','GOPROXY=off','-e','CARGO_NET_OFFLINE=true',name,'timeout','--signal=KILL','80',*av],timeout=96,check=False)
                    item={'claim':c['claim'],'argv':av,'directory':str(wd),'exit':result.returncode,'output':(result.stdout+result.stderr).decode(errors='replace')[-2300:]}
                    runs.append(item)
                    if result.returncode:issues.append(item);break
        finally:command(['docker','rm','-f',name],check=False)
        (out/'executions.json').write_text(json.dumps(runs,indent=1))
        if issues:
            req="""A documented public command just failed in a clean container after the official reference solution was applied. Decide whether executing it as shown was a faithful reading of an explicit public claim or the probe itself omitted a specifically stated prerequisite/used a wrong directory/placeholder/unsupported optional action. Missing files, wrong paths, undeclared test dependencies, and a demo that always breaks even after the proper repair are genuine defects. Explain the error actually observed, and suggest a precise fix to make the advertised normal entry point usable, or remove a misleading incidental claim if a private author-only script was named. Do not request changing the reference computation to weaken the verifier. Return the specified JSON."""
            payload=public(task)+'\n\nApplied files\n'+texts(task,'solution')+'\n\nExecuted:\n'+json.dumps(issues,indent=1)
            reply,stop,u=chat([dict(role='system',content=req),dict(role='user',content=payload[:140000])],'d',5200,0.2,True,budget=1200,json_mode=verdict)
            v=json.loads(reply)
        else:v={'decision':'commands_passed','executions':len(runs)}
        (out/'verdict.json').write_text(json.dumps(v,indent=1))
        print(time.strftime('%H:%M:%S'),t.name,v['decision'],flush=True)
    except Exception:(out/'error').write_text(traceback.format_exc()[-1600:])
def main():
    live={};seen=set()
    with F.ThreadPoolExecutor(max_workers=18) as pool:
        while True:
            for t in sorted((ROOT/'admitted').iterdir(),key=lambda p:p.stat().st_mtime_ns):
                if not (t/'environment/project').is_dir():continue
                key=digest(t)
                if key in seen or (ROOT/'public-check'/t.name/key/'verdict.json').exists():continue
                if len(live)>=18:break
                seen.add(key);live[pool.submit(runcheck,t,key)]=t.name
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(7)
if __name__=='__main__':main()
