"""Behavioral regression of a previous version's solution against the strengthened task."""
import concurrent.futures as F
import json,os,shutil,subprocess,time,traceback
from api import ROOT
from sharedhash import digest
from desk import image_tag,command

def trial(src,task,name,mode,folder):
    command(['docker','run','-d','--name',name,'--network=none','--cpus=2','--memory=3g','--pids-limit=500','--entrypoint','/bin/sh',image_tag(task/'environment'),'-c','sleep 680'])
    try:
        if mode=='reference':
            command(['docker','cp',str(src)+'/.',name+':/solution'])
            result=command(['docker','exec',name,'bash','/solution/solve.sh'],timeout=120,check=False)
            if result.returncode:
                (folder/(mode+'.log')).write_bytes(result.stderr[-2500:]);return 0
            command(['docker','exec',name,'rm','-rf','/solution'])
        else:
            for leaf in ('usr','work'):
                part=src/leaf
                if part.is_dir():command(['docker','cp',str(part)+'/.',name+':/'+leaf])
        command(['docker','cp',str(task/'tests')+'/.',name+':/tests'])
        result=command(['docker','exec',name,'bash','/tests/test.sh'],timeout=420,check=False)
        (folder/(mode+'.log')).write_bytes((result.stdout+result.stderr)[-7000:])
        reward=command(['docker','exec',name,'cat','/logs/verifier/reward.txt']).stdout.strip()
        if reward not in (b'0',b'1'):raise ValueError('no reward')
        return int(reward)
    finally:command(['docker','rm','-f',name],check=False)
def explore(t,job,new):
    n=t.name;d=ROOT/'regress-upgrades'/n/new;d.mkdir(parents=True,exist_ok=True)
    try:
        task=d/'task';shutil.copytree(t,task,dirs_exist_ok=True)
        if digest(task)!=new:return
        old=job.name
        ret={'old':old,'new':new}
        ret['previous_reference']=trial(job/'previous/solution',task,'rsi-regress-'+new[:18],'reference',d)
        direct=ROOT/'desk'/n/old
        if (direct/'result.json').exists() and json.loads((direct/'result.json').read_text()).get('reward')==1:
            ret['previous_independent']=trial(direct/'changes',task,'rsi-regress-public-'+new[:18],'independent',d)
        (d/'outcome.json').write_text(json.dumps(ret))
        print(time.strftime('%H:%M:%S'),n,ret['previous_reference'],ret.get('previous_independent'),flush=True)
    except Exception:(d/'error').write_text(traceback.format_exc()[-1300:])
def main():
    live={};seen=set()
    with F.ThreadPoolExecutor(max_workers=7) as pool:
        while True:
            for f in (ROOT/'upgrades').glob('*/*/finished'):
                j=f.parent;new=f.read_text().strip();n=j.parent.name
                if new in seen or len(new)!=64 or (ROOT/'regress-upgrades'/n/new/'outcome.json').exists():continue
                if not (j/'previous/solution/solve.sh').exists() or not (j/'reason.txt').read_text().startswith('hard\n'):continue
                t=ROOT/'admitted'/n
                if not t.is_dir() or digest(t)!=new:continue
                if len(live)>=7:break
                seen.add(new);live[pool.submit(explore,t,j,new)]=n
            for f in list(live):
                if f.done():f.result();del live[f]
            time.sleep(8)
if __name__=='__main__':main()
